"""RabbitMQ topology, message contracts, and resilient publishing utilities."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Optional

from shared.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DenoiseTaskMessage:
    """Event published by api-service when a new audio denoising job is submitted."""

    job_id: str
    input_path: str
    output_path: str
    model_name: str
    apply_deesser: bool = True
    deesser_threshold: float = 0.3
    reference_clean_path: Optional[str] = None
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            object.__setattr__(
                self, "created_at", datetime.now(timezone.utc).isoformat()
            )

    def to_json(self) -> str:
        """Serialize message payload to JSON."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: bytes | str) -> "DenoiseTaskMessage":
        """Deserialize message payload from JSON."""
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        return cls(**data)


@dataclass(frozen=True)
class DenoiseResultMessage:
    """Event published by audio-worker upon task completion or failure."""

    job_id: str
    status: str
    model_name: str
    output_path: Optional[str] = None
    processing_time_ms: Optional[float] = None
    pesq: Optional[float] = None
    stoi: Optional[float] = None
    si_snr_db: Optional[float] = None
    error_message: Optional[str] = None
    finished_at: str = ""

    def __post_init__(self) -> None:
        if not self.finished_at:
            object.__setattr__(
                self, "finished_at", datetime.now(timezone.utc).isoformat()
            )

    def to_json(self) -> str:
        """Serialize result message to JSON."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: bytes | str) -> "DenoiseResultMessage":
        """Deserialize result message from JSON."""
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        return cls(**data)


def declare_topology(channel: Any, settings: Settings) -> None:
    """Declare RabbitMQ exchanges, durable queues, and dead-letter routing."""
    channel.exchange_declare(
        exchange=settings.dlq_exchange_name,
        exchange_type="fanout",
        durable=True,
    )
    channel.queue_declare(queue=settings.dlq_queue, durable=True)
    channel.queue_bind(
        queue=settings.dlq_queue,
        exchange=settings.dlq_exchange_name,
    )

    channel.exchange_declare(
        exchange=settings.exchange_name,
        exchange_type="direct",
        durable=True,
    )
    channel.queue_declare(
        queue=settings.tasks_queue,
        durable=True,
        arguments={"x-dead-letter-exchange": settings.dlq_exchange_name},
    )
    channel.queue_bind(
        queue=settings.tasks_queue,
        exchange=settings.exchange_name,
        routing_key=settings.tasks_routing_key,
    )

    channel.queue_declare(queue=settings.results_queue, durable=True)
    channel.queue_bind(
        queue=settings.results_queue,
        exchange=settings.exchange_name,
        routing_key=settings.results_routing_key,
    )


def create_blocking_connection(
    rabbitmq_url: str, max_attempts: int = 10, delay_sec: float = 2.0
) -> Any:
    """Open a pika BlockingConnection with linear retry/backoff."""
    import pika

    params = pika.URLParameters(rabbitmq_url)
    params.heartbeat = 60
    params.blocked_connection_timeout = 30

    last_error: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return pika.BlockingConnection(params)
        except Exception as exc:
            last_error = exc
            logger.warning(
                "RabbitMQ connection attempt %d/%d failed: %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(delay_sec)

    raise RuntimeError(
        f"Could not connect to RabbitMQ after {max_attempts} attempts"
    ) from last_error


def publish_message(
    settings: Settings,
    routing_key: str,
    body: str,
    message_id: Optional[str] = None,
) -> None:
    """Publish a persistent JSON message to the configured RabbitMQ exchange."""
    import pika

    connection = create_blocking_connection(settings.rabbitmq_url, max_attempts=5)
    try:
        channel = connection.channel()
        declare_topology(channel, settings)
        properties = pika.BasicProperties(
            delivery_mode=2,  # persistent message
            content_type="application/json",
            message_id=message_id,
        )
        channel.basic_publish(
            exchange=settings.exchange_name,
            routing_key=routing_key,
            body=body.encode("utf-8"),
            properties=properties,
        )
    finally:
        if connection.is_open:
            connection.close()
