"""Configuration settings loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application configuration for API service and audio worker."""

    database_url: str
    rabbitmq_url: str
    data_dir: Path
    uploads_dir: Path
    results_dir: Path
    checkpoints_dir: Path
    unet_weights_path: Path
    exchange_name: str = "voice.denoise"
    tasks_queue: str = "audio.denoise.tasks"
    tasks_routing_key: str = "denoise.task"
    results_queue: str = "audio.denoise.results"
    results_routing_key: str = "denoise.result"
    dlq_exchange_name: str = "voice.denoise.dlx"
    dlq_queue: str = "audio.denoise.dlq"


def load_settings() -> Settings:
    """Load runtime settings from environment variables with sensible defaults."""
    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    uploads_dir = data_dir / "uploads"
    results_dir = data_dir / "results"
    checkpoints_dir = data_dir / "checkpoints"
    unet_weights = Path(
        os.getenv("UNET_WEIGHTS_PATH", str(checkpoints_dir / "best_model.pth"))
    )

    for directory in (data_dir, uploads_dir, results_dir, checkpoints_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://voice_user:voice_pass@localhost:5432/voice_cleanse",
        ),
        rabbitmq_url=os.getenv(
            "RABBITMQ_URL",
            "amqp://guest:guest@localhost:5672/%2F",
        ),
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        unet_weights_path=unet_weights,
    )
