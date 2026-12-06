"""Asynchronous RabbitMQ worker that consumes denoising tasks, runs ML/DSP models, and publishes results."""

import logging
from pathlib import Path
from typing import Any, Callable, Optional

from shared.audio_dsp import run_denoising_pipeline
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
logger = logging.getLogger("audio-worker")


def process_task_message(
    raw_body: bytes | str,
    settings: Settings,
    repo: JobRepository,
    result_publisher: Optional[Callable[[str, str, Optional[str]], None]] = None,
) -> bool:
    """Process one DenoiseTaskMessage: denoise audio, save metrics, and emit a result event.

    Returns True if processing succeeded (ack), False if it failed (nack -> DLQ).
    """
    publish_fn = result_publisher or (
        lambda routing_key, body, msg_id: publish_message(
            settings, routing_key, body, message_id=msg_id
        )
    )

    task = DenoiseTaskMessage.from_json(raw_body)
    logger.info(
        "Processing job %s with model=%s (deesser=%s)",
        task.job_id,
        task.model_name,
        task.apply_deesser,
    )

    repo.update_status(
        job_id=task.job_id,
        status="PROCESSING",
        source_service="audio-worker",
        event_type="PROCESSING_STARTED",
        payload={"model_name": task.model_name},
    )

    try:
        ref_path = Path(task.reference_clean_path) if task.reference_clean_path else None
        outcome = run_denoising_pipeline(
            input_path=Path(task.input_path),
            output_path=Path(task.output_path),
            model_name=task.model_name,
            unet_weights_path=settings.unet_weights_path,
            apply_deesser_flag=task.apply_deesser,
            deesser_threshold=task.deesser_threshold,
            reference_clean_path=ref_path,
        )

        repo.save_metrics(
            job_id=task.job_id,
            processing_time_ms=outcome.processing_time_ms,
            duration_sec=outcome.duration_sec,
            sample_rate=outcome.sample_rate,
            pesq=outcome.pesq,
            stoi=outcome.stoi,
            si_snr_db=outcome.si_snr_db,
        )

        repo.update_status(
            job_id=task.job_id,
            status="COMPLETED",
            source_service="audio-worker",
            event_type="PROCESSING_COMPLETED",
            output_path=str(outcome.output_path),
            payload={
                "processing_time_ms": outcome.processing_time_ms,
                "duration_sec": outcome.duration_sec,
                "pesq": outcome.pesq,
                "stoi": outcome.stoi,
                "si_snr_db": outcome.si_snr_db,
            },
        )

        result_msg = DenoiseResultMessage(
            job_id=task.job_id,
            status="COMPLETED",
            model_name=task.model_name,
            output_path=str(outcome.output_path),
            processing_time_ms=outcome.processing_time_ms,
            pesq=outcome.pesq,
            stoi=outcome.stoi,
            si_snr_db=outcome.si_snr_db,
        )
        publish_fn(settings.results_routing_key, result_msg.to_json(), task.job_id)
        logger.info(
            "Completed job %s in %.2f ms",
            task.job_id,
            outcome.processing_time_ms,
        )
        return True

    except Exception as exc:
        logger.exception("Job %s failed: %s", task.job_id, exc)
        repo.update_status(
            job_id=task.job_id,
            status="FAILED",
            source_service="audio-worker",
            event_type="PROCESSING_FAILED",
            error_message=str(exc),
            payload={"error": str(exc)},
        )
        result_msg = DenoiseResultMessage(
            job_id=task.job_id,
            status="FAILED",
            model_name=task.model_name,
            error_message=str(exc),
        )
        try:
            publish_fn(settings.results_routing_key, result_msg.to_json(), task.job_id)
        except Exception as pub_exc:
            logger.error("Failed to publish failure event for job %s: %s", task.job_id, pub_exc)
        return False


def run_worker() -> None:
    """Start blocking RabbitMQ consumer loop for audio denoising tasks."""
    settings = load_settings()
    repo = JobRepository(settings.database_url)

    connection = create_blocking_connection(
        settings.rabbitmq_url, max_attempts=30, delay_sec=2.0
    )
    channel = connection.channel()
    declare_topology(channel, settings)
    channel.basic_qos(prefetch_count=1)

    def _on_message(ch: Any, method: Any, _props: Any, body: bytes) -> None:
        ok = False
        try:
            ok = process_task_message(body, settings=settings, repo=repo)
        except Exception as exc:
            logger.exception("Unhandled error parsing task message: %s", exc)
            ok = False

        if ok:
            ch.basic_ack(delivery_tag=method.delivery_tag)
        else:
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    channel.basic_consume(
        queue=settings.tasks_queue,
        on_message_callback=_on_message,
    )
    logger.info(
        "audio-worker started; waiting for messages on queue '%s'",
        settings.tasks_queue,
    )
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        logger.info("audio-worker shutting down...")
        channel.stop_consuming()
    finally:
        if connection.is_open:
            connection.close()


if __name__ == "__main__":
    run_worker()
