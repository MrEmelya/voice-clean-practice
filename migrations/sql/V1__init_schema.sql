-- V1__init_schema.sql
-- Initial PostgreSQL schema for Voice Cleanse asynchronous audio denoising platform

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS audio_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    original_filename VARCHAR(255) NOT NULL,
    input_path TEXT NOT NULL,
    output_path TEXT,
    reference_clean_path TEXT,
    model_name VARCHAR(50) NOT NULL CHECK (model_name IN ('unet', 'rnnoise', 'noisereduce')),
    apply_deesser BOOLEAN NOT NULL DEFAULT TRUE,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'QUEUED', 'PROCESSING', 'COMPLETED', 'FAILED')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS audio_metrics (
    id SERIAL PRIMARY KEY,
    job_id UUID NOT NULL UNIQUE REFERENCES audio_jobs(id) ON DELETE CASCADE,
    pesq DOUBLE PRECISION,
    stoi DOUBLE PRECISION,
    si_snr_db DOUBLE PRECISION,
    processing_time_ms DOUBLE PRECISION NOT NULL,
    duration_sec DOUBLE PRECISION,
    sample_rate INTEGER NOT NULL DEFAULT 16000,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS job_events (
    id BIGSERIAL PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES audio_jobs(id) ON DELETE CASCADE,
    event_type VARCHAR(64) NOT NULL,
    source_service VARCHAR(64) NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
