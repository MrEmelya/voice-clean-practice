"""Configuration settings loaded from environment variables or HashiCorp Vault."""

from dataclasses import dataclass
import os
from pathlib import Path
import time

import hvac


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


def _fetch_vault_secrets() -> dict:
    """Read application secrets from HashiCorp Vault KV v2."""
    vault_addr = os.getenv("VAULT_ADDR")
    if not vault_addr:
        return {}

    vault_token = os.getenv("VAULT_TOKEN", "dev-only-token")
    client = hvac.Client(url=vault_addr, token=vault_token)

    for attempt in range(10):
        try:
            response = client.secrets.kv.v2.read_secret_version(
                path="voice-clean/app"
            )
            return response["data"]["data"]
        except Exception:
            if attempt == 9:
                raise
            time.sleep(2)

    return {}


def load_settings() -> Settings:
    """Load runtime settings from Vault (if configured) or environment variables."""
    vault_secrets = _fetch_vault_secrets()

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
        database_url=vault_secrets.get("DATABASE_URL")
        or os.getenv(
            "DATABASE_URL",
            "postgresql://voice_user:voice_pass@localhost:5432/voice_cleanse",
        ),
        rabbitmq_url=vault_secrets.get("RABBITMQ_URL")
        or os.getenv(
            "RABBITMQ_URL",
            "amqp://guest:guest@localhost:5672/%2F",
        ),
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        unet_weights_path=unet_weights,
    )