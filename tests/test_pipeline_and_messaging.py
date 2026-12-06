"""Unit and integration tests for Voice Cleanse DSP pipeline, worker, and migrations."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from services.audio_worker.worker import process_task_message
from shared.audio_dsp import (
    SimpleUNet,
    compute_metrics,
    load_wav_mono,
    run_denoising_pipeline,
    save_wav_mono,
)
from shared.config import Settings
from shared.messaging import DenoiseResultMessage, DenoiseTaskMessage


class FakeJobRepository:
    """In-memory stand-in for JobRepository to test worker orchestration."""

    def __init__(self) -> None:
        self.statuses = []
        self.metrics = []

    def update_status(
        self,
        job_id: str,
        status: str,
        source_service: str,
        event_type: str,
        output_path=None,
        error_message=None,
        payload=None,
    ) -> None:
        self.statuses.append(
            {
                "job_id": job_id,
                "status": status,
                "source_service": source_service,
                "event_type": event_type,
                "output_path": output_path,
                "error_message": error_message,
                "payload": payload,
            }
        )

    def save_metrics(self, **kwargs) -> None:
        self.metrics.append(kwargs)


class TestVoiceCleansePlatform(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(
            database_url="postgresql://unused",
            rabbitmq_url="amqp://unused",
            data_dir=self.root,
            uploads_dir=self.root / "uploads",
            results_dir=self.root / "results",
            checkpoints_dir=self.root / "checkpoints",
            unet_weights_path=self.root / "checkpoints" / "best_model.pth",
        )
        for d in (
            self.settings.uploads_dir,
            self.settings.results_dir,
            self.settings.checkpoints_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _create_test_wavs(self, duration_sec: float = 1.5):
        sr = 16000
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        clean = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        rng = np.random.default_rng(42)
        noisy = np.clip(clean + 0.08 * rng.standard_normal(len(clean)), -1.0, 1.0).astype(
            np.float32
        )
        clean_path = self.settings.uploads_dir / "clean.wav"
        noisy_path = self.settings.uploads_dir / "noisy.wav"
        save_wav_mono(clean_path, clean, sr)
        save_wav_mono(noisy_path, noisy, sr)
        return clean_path, noisy_path

    def test_simple_unet_forward_shape(self) -> None:
        model = SimpleUNet()
        x = torch.randn(1, 1, 257, 187)
        y = model(x)
        self.assertEqual(y.shape, (1, 1, 257, 187))

    def test_unet_pipeline_with_checkpoint_and_deesser(self) -> None:
        model = SimpleUNet()
        torch.save(model.state_dict(), self.settings.unet_weights_path)
        clean_path, noisy_path = self._create_test_wavs(duration_sec=3.2)
        out_path = self.settings.results_dir / "out_unet.wav"

        outcome = run_denoising_pipeline(
            input_path=noisy_path,
            output_path=out_path,
            model_name="unet",
            unet_weights_path=self.settings.unet_weights_path,
            apply_deesser_flag=True,
            deesser_threshold=0.3,
            reference_clean_path=clean_path,
        )

        self.assertTrue(out_path.exists())
        audio, sr = load_wav_mono(out_path)
        self.assertEqual(sr, 16000)
        self.assertGreater(len(audio), 0)
        self.assertIsNotNone(outcome.si_snr_db)
        self.assertGreater(outcome.processing_time_ms, 0.0)

    def test_messaging_roundtrip(self) -> None:
        task = DenoiseTaskMessage(
            job_id="11111111-1111-1111-1111-111111111111",
            input_path="/data/uploads/noisy.wav",
            output_path="/data/results/clean.wav",
            model_name="noisereduce",
            apply_deesser=True,
            deesser_threshold=0.35,
        )
        decoded_task = DenoiseTaskMessage.from_json(task.to_json())
        self.assertEqual(decoded_task.job_id, task.job_id)
        self.assertEqual(decoded_task.model_name, "noisereduce")
        self.assertAlmostEqual(decoded_task.deesser_threshold, 0.35)

        result = DenoiseResultMessage(
            job_id=task.job_id,
            status="COMPLETED",
            model_name="noisereduce",
            output_path="/data/results/clean.wav",
            processing_time_ms=48.0,
            si_snr_db=3.01,
        )
        decoded_res = DenoiseResultMessage.from_json(result.to_json())
        self.assertEqual(decoded_res.status, "COMPLETED")
        self.assertEqual(decoded_res.si_snr_db, 3.01)

    def test_worker_processes_task_and_publishes_result(self) -> None:
        clean_path, noisy_path = self._create_test_wavs(duration_sec=1.5)
        out_path = self.settings.results_dir / "worker_out.wav"
        job_id = "22222222-2222-2222-2222-222222222222"

        task = DenoiseTaskMessage(
            job_id=job_id,
            input_path=str(noisy_path),
            output_path=str(out_path),
            model_name="noisereduce",
            apply_deesser=True,
            reference_clean_path=str(clean_path),
        )

        fake_repo = FakeJobRepository()
        published = []

        def fake_publish(routing_key, body, msg_id):
            published.append((routing_key, body, msg_id))

        ok = process_task_message(
            task.to_json(),
            settings=self.settings,
            repo=fake_repo,  # type: ignore[arg-type]
            result_publisher=fake_publish,
        )

        self.assertTrue(ok)
        self.assertTrue(out_path.exists())
        self.assertEqual([s["status"] for s in fake_repo.statuses], ["PROCESSING", "COMPLETED"])
        self.assertEqual(len(fake_repo.metrics), 1)
        self.assertEqual(len(published), 1)
        routing_key, body, msg_id = published[0]
        self.assertEqual(routing_key, self.settings.results_routing_key)
        self.assertEqual(msg_id, job_id)
        res_msg = DenoiseResultMessage.from_json(body)
        self.assertEqual(res_msg.status, "COMPLETED")

    def test_worker_handles_missing_input_gracefully(self) -> None:
        job_id = "33333333-3333-3333-3333-333333333333"
        task = DenoiseTaskMessage(
            job_id=job_id,
            input_path=str(self.settings.uploads_dir / "does_not_exist.wav"),
            output_path=str(self.settings.results_dir / "never.wav"),
            model_name="noisereduce",
        )
        fake_repo = FakeJobRepository()
        published = []

        ok = process_task_message(
            task.to_json(),
            settings=self.settings,
            repo=fake_repo,  # type: ignore[arg-type]
            result_publisher=lambda rk, b, m: published.append((rk, b, m)),
        )

        self.assertFalse(ok)
        self.assertEqual([s["status"] for s in fake_repo.statuses], ["PROCESSING", "FAILED"])
        self.assertEqual(len(published), 1)
        self.assertEqual(DenoiseResultMessage.from_json(published[0][1]).status, "FAILED")

    def test_flyway_migrations_present_and_ordered(self) -> None:
        sql_dir = Path(__file__).resolve().parents[1] / "migrations" / "sql"
        files = sorted(p.name for p in sql_dir.glob("V*__*.sql"))
        self.assertEqual(
            files,
            ["V1__init_schema.sql", "V2__add_models_catalog_and_indexes.sql"],
        )


if __name__ == "__main__":
    unittest.main()
