"""PostgreSQL repository helpers for Voice Cleanse services."""

from contextlib import contextmanager
import json
import logging
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)


@contextmanager
def db_cursor(database_url: str) -> Generator[Any, None, None]:
    """Yield a psycopg cursor inside an atomic transaction."""
    import psycopg
    from psycopg.rows import dict_row

    conn = psycopg.connect(database_url, row_factory=dict_row)
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class JobRepository:
    """Database access layer for audio denoising jobs, metrics, and audit events."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def check_health(self) -> bool:
        """Verify PostgreSQL connectivity."""
        with db_cursor(self.database_url) as cur:
            cur.execute("SELECT 1 AS ok")
            row = cur.fetchone()
            return bool(row and row["ok"] == 1)

    def list_models(self) -> List[Dict[str, Any]]:
        """Return active denoising models and their reference benchmark metrics."""
        with db_cursor(self.database_url) as cur:
            cur.execute(
                """
                SELECT code, display_name, architecture_type, description,
                       supports_gpu, avg_pesq, avg_stoi, avg_si_snr_db, avg_time_ms, is_active
                FROM denoising_models
                WHERE is_active = TRUE
                ORDER BY code
                """
            )
            return list(cur.fetchall())

    def create_job(
        self,
        job_id: str,
        original_filename: str,
        input_path: str,
        model_name: str,
        apply_deesser: bool = True,
        deesser_threshold: float = 0.3,
        reference_clean_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert a new PENDING denoising job and record creation event."""
        with db_cursor(self.database_url) as cur:
            cur.execute(
                """
                INSERT INTO audio_jobs (
                    id, original_filename, input_path, reference_clean_path,
                    model_name, apply_deesser, deesser_threshold, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'PENDING')
                RETURNING *
                """,
                (
                    job_id,
                    original_filename,
                    input_path,
                    reference_clean_path,
                    model_name,
                    apply_deesser,
                    deesser_threshold,
                ),
            )
            job = dict(cur.fetchone())
            self._insert_event(
                cur,
                job_id=job_id,
                event_type="JOB_CREATED",
                source_service="api-service",
                payload={"model_name": model_name, "filename": original_filename},
            )
            return job

    def update_status(
        self,
        job_id: str,
        status: str,
        source_service: str,
        event_type: str,
        output_path: Optional[str] = None,
        error_message: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update job lifecycle status and append an audit event."""
        with db_cursor(self.database_url) as cur:
            if status in ("COMPLETED", "FAILED"):
                cur.execute(
                    """
                    UPDATE audio_jobs
                    SET status = %s,
                        output_path = COALESCE(%s, output_path),
                        error_message = %s,
                        updated_at = NOW(),
                        completed_at = NOW()
                    WHERE id = %s
                    """,
                    (status, output_path, error_message, job_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE audio_jobs
                    SET status = %s,
                        updated_at = NOW()
                    WHERE id = %s
                    """,
                    (status, job_id),
                )
            self._insert_event(
                cur,
                job_id=job_id,
                event_type=event_type,
                source_service=source_service,
                payload=payload or {"status": status},
            )

    def save_metrics(
        self,
        job_id: str,
        processing_time_ms: float,
        duration_sec: float,
        sample_rate: int = 16000,
        pesq: Optional[float] = None,
        stoi: Optional[float] = None,
        si_snr_db: Optional[float] = None,
    ) -> None:
        """Persist audio quality and latency metrics for a completed job."""
        with db_cursor(self.database_url) as cur:
            cur.execute(
                """
                INSERT INTO audio_metrics (
                    job_id, pesq, stoi, si_snr_db,
                    processing_time_ms, duration_sec, sample_rate
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (job_id) DO UPDATE SET
                    pesq = EXCLUDED.pesq,
                    stoi = EXCLUDED.stoi,
                    si_snr_db = EXCLUDED.si_snr_db,
                    processing_time_ms = EXCLUDED.processing_time_ms,
                    duration_sec = EXCLUDED.duration_sec,
                    sample_rate = EXCLUDED.sample_rate
                """,
                (
                    job_id,
                    pesq,
                    stoi,
                    si_snr_db,
                    processing_time_ms,
                    duration_sec,
                    sample_rate,
                ),
            )

    def record_event(
        self,
        job_id: str,
        event_type: str,
        source_service: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an independent audit event for a job."""
        with db_cursor(self.database_url) as cur:
            self._insert_event(
                cur,
                job_id=job_id,
                event_type=event_type,
                source_service=source_service,
                payload=payload or {},
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a job with its metrics and event timeline."""
        with db_cursor(self.database_url) as cur:
            cur.execute(
                """
                SELECT j.*, m.pesq, m.stoi, m.si_snr_db,
                       m.processing_time_ms, m.duration_sec, m.sample_rate
                FROM audio_jobs j
                LEFT JOIN audio_metrics m ON m.job_id = j.id
                WHERE j.id = %s
                """,
                (job_id,),
            )
            row = cur.fetchone()
            if not row:
                return None

            job = dict(row)
            cur.execute(
                """
                SELECT event_type, source_service, payload, created_at
                FROM job_events
                WHERE job_id = %s
                ORDER BY created_at ASC, id ASC
                """,
                (job_id,),
            )
            job["events"] = [dict(e) for e in cur.fetchall()]
            return job

    def list_jobs(self, limit: int = 50, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """List recent audio denoising jobs."""
        with db_cursor(self.database_url) as cur:
            if status:
                cur.execute(
                    """
                    SELECT j.id, j.original_filename, j.model_name, j.apply_deesser,
                           j.status, j.created_at, j.completed_at,
                           m.processing_time_ms, m.pesq, m.stoi, m.si_snr_db
                    FROM audio_jobs j
                    LEFT JOIN audio_metrics m ON m.job_id = j.id
                    WHERE j.status = %s
                    ORDER BY j.created_at DESC
                    LIMIT %s
                    """,
                    (status, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT j.id, j.original_filename, j.model_name, j.apply_deesser,
                           j.status, j.created_at, j.completed_at,
                           m.processing_time_ms, m.pesq, m.stoi, m.si_snr_db
                    FROM audio_jobs j
                    LEFT JOIN audio_metrics m ON m.job_id = j.id
                    ORDER BY j.created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            return list(cur.fetchall())

    @staticmethod
    def _insert_event(
        cur: Any,
        job_id: str,
        event_type: str,
        source_service: str,
        payload: Dict[str, Any],
    ) -> None:
        cur.execute(
            """
            INSERT INTO job_events (job_id, event_type, source_service, payload)
            VALUES (%s, %s, %s, %s::jsonb)
            """,
            (job_id, event_type, source_service, json.dumps(payload, ensure_ascii=False)),
        )
