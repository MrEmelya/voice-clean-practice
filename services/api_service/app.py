"""FastAPI gateway service: accepts audio denoising jobs, persists them, and exchanges events via RabbitMQ."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import threading
from typing import Any, Dict, Literal, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from shared.config import Settings, load_settings
from shared.db import JobRepository
from shared.messaging import (
    DenoiseResultMessage,
    DenoiseTaskMessage,
    create_blocking_connection,
    declare_topology,
    publish_message,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api-service")


class ResultConsumerThread(threading.Thread):
    """Background RabbitMQ consumer listening for worker completion/failure notifications."""

    def __init__(self, settings: Settings, repo: JobRepository) -> None:
        super().__init__(daemon=True, name="rabbitmq-result-consumer")
        self.settings = settings
        self.repo = repo
        self._stop_event = threading.Event()
        self._connection: Any = None

    def stop(self) -> None:
        self._stop_event.set()
        if self._connection is not None and self._connection.is_open:
            try:
                self._connection.add_callback_threadsafe(self._connection.close)
            except Exception:
                pass

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._connection = create_blocking_connection(
                    self.settings.rabbitmq_url, max_attempts=30, delay_sec=2.0
                )
                channel = self._connection.channel()
                declare_topology(channel, self.settings)
                channel.basic_qos(prefetch_count=10)

                def _on_result(ch: Any, method: Any, _props: Any, body: bytes) -> None:
                    try:
                        msg = DenoiseResultMessage.from_json(body)
                        self.repo.record_event(
                            job_id=msg.job_id,
                            event_type="RESULT_EVENT_RECEIVED",
                            source_service="api-service",
                            payload={
                                "status": msg.status,
                                "model_name": msg.model_name,
                                "processing_time_ms": msg.processing_time_ms,
                                "pesq": msg.pesq,
                                "stoi": msg.stoi,
                                "si_snr_db": msg.si_snr_db,
                                "error_message": msg.error_message,
                            },
                        )
                        logger.info(
                            "Received async result for job %s: status=%s",
                            msg.job_id,
                            msg.status,
                        )
                        ch.basic_ack(delivery_tag=method.delivery_tag)
                    except Exception as exc:
                        logger.exception("Failed to handle result message: %s", exc)
                        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

                channel.basic_consume(
                    queue=self.settings.results_queue,
                    on_message_callback=_on_result,
                )
                logger.info("Listening for results on queue '%s'", self.settings.results_queue)
                channel.start_consuming()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning("Result consumer reconnecting after error: %s", exc)
                self._stop_event.wait(3.0)


def create_app(
    settings: Optional[Settings] = None,
    repo: Optional[JobRepository] = None,
    publisher: Optional[Any] = None,
    enable_result_consumer: bool = True,
) -> FastAPI:
    """Application factory supporting dependency injection for unit/integration tests."""
    app_settings = settings or load_settings()
    job_repo = repo or JobRepository(app_settings.database_url)
    publish_fn = publisher or (
        lambda routing_key, body, msg_id: publish_message(
            app_settings, routing_key, body, message_id=msg_id
        )
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        listener: Optional[ResultConsumerThread] = None
        if enable_result_consumer:
            listener = ResultConsumerThread(app_settings, job_repo)
            listener.start()
        try:
            yield
        finally:
            if listener is not None:
                listener.stop()

    app = FastAPI(
        title="Voice Cleanse API",
        description=(
            "Асинхронный сервис очистки речи от паразитных звуков "
            "(U-Net, RNNoise, NoiseReduce + De-esser) с очередью RabbitMQ и PostgreSQL."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["system"])
    def health() -> Dict[str, Any]:
        db_ok = job_repo.check_health()
        return {"status": "ok" if db_ok else "degraded", "database": db_ok}

    @app.get("/api/v1/models", tags=["models"])
    def list_models() -> Dict[str, Any]:
        return {"models": job_repo.list_models()}

    @app.post("/api/v1/jobs", status_code=202, tags=["jobs"])
    async def create_denoise_job(
        file: UploadFile = File(..., description="Зашумлённый WAV-файл"),
        reference_file: Optional[UploadFile] = File(
            None, description="Опциональный эталонный чистый WAV-файл для расчёта PESQ/STOI/SI-SNR"
        ),
        model_name: Literal["unet", "rnnoise", "noisereduce"] = Form("unet"),
        apply_deesser: bool = Form(True),
        deesser_threshold: float = Form(0.3),
    ) -> Dict[str, Any]:
        if not (0.0 < deesser_threshold <= 1.0):
            raise HTTPException(
                status_code=422,
                detail="deesser_threshold must be in range (0.0, 1.0]",
            )

        filename = Path(file.filename or "audio.wav").name
        if not filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav files are supported")

        job_id = str(uuid.uuid4())
        input_path = app_settings.uploads_dir / f"{job_id}_{filename}"
        output_path = app_settings.results_dir / f"{job_id}_cleaned_{model_name}.wav"

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        input_path.write_bytes(content)

        ref_path_str: Optional[str] = None
        if reference_file is not None and reference_file.filename:
            ref_name = Path(reference_file.filename).name
            ref_path = app_settings.uploads_dir / f"{job_id}_ref_{ref_name}"
            ref_bytes = await reference_file.read()
            if ref_bytes:
                ref_path.write_bytes(ref_bytes)
                ref_path_str = str(ref_path)

        job = job_repo.create_job(
            job_id=job_id,
            original_filename=filename,
            input_path=str(input_path),
            model_name=model_name,
            apply_deesser=apply_deesser,
            deesser_threshold=deesser_threshold,
            reference_clean_path=ref_path_str,
        )

        task_msg = DenoiseTaskMessage(
            job_id=job_id,
            input_path=str(input_path),
            output_path=str(output_path),
            model_name=model_name,
            apply_deesser=apply_deesser,
            deesser_threshold=deesser_threshold,
            reference_clean_path=ref_path_str,
        )

        try:
            publish_fn(app_settings.tasks_routing_key, task_msg.to_json(), job_id)
            job_repo.update_status(
                job_id=job_id,
                status="QUEUED",
                source_service="api-service",
                event_type="TASK_PUBLISHED",
                payload={"queue": app_settings.tasks_queue, "model_name": model_name},
            )
        except Exception as exc:
            job_repo.update_status(
                job_id=job_id,
                status="FAILED",
                source_service="api-service",
                event_type="PUBLISH_FAILED",
                error_message=str(exc),
                payload={"error": str(exc)},
            )
            raise HTTPException(
                status_code=503,
                detail=f"Failed to enqueue job to RabbitMQ: {exc}",
            ) from exc

        return {
            "job_id": str(job["id"]),
            "status": "QUEUED",
            "model_name": model_name,
            "status_url": f"/api/v1/jobs/{job_id}",
            "download_url": f"/api/v1/jobs/{job_id}/download",
        }

    @app.get("/api/v1/jobs", tags=["jobs"])
    def list_jobs(
        limit: int = Query(50, ge=1, le=200),
        status: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        return {"jobs": job_repo.list_jobs(limit=limit, status=status)}

    @app.get("/api/v1/jobs/{job_id}", tags=["jobs"])
    def get_job(job_id: str) -> Dict[str, Any]:
        job = job_repo.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/v1/jobs/{job_id}/download", tags=["jobs"])
    def download_result(job_id: str) -> FileResponse:
        job = job_repo.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] != "COMPLETED" or not job.get("output_path"):
            raise HTTPException(
                status_code=409,
                detail=f"Job is not ready for download (status={job['status']})",
            )
        out_file = Path(job["output_path"])
        if not out_file.exists():
            raise HTTPException(status_code=404, detail="Cleaned audio file not found on disk")
        return FileResponse(
            path=str(out_file),
            media_type="audio/wav",
            filename=f"cleaned_{job['model_name']}_{job['original_filename']}",
        )

    return app


app = create_app()
