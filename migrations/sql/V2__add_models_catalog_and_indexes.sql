-- V2__add_models_catalog_and_indexes.sql
-- Adds denoising_models reference catalog (seeded with benchmark data),
-- deesser_threshold configuration column, and query performance indexes.

ALTER TABLE audio_jobs
    ADD COLUMN IF NOT EXISTS deesser_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.3
    CHECK (deesser_threshold > 0.0 AND deesser_threshold <= 1.0);

CREATE TABLE IF NOT EXISTS denoising_models (
    code VARCHAR(50) PRIMARY KEY,
    display_name VARCHAR(100) NOT NULL,
    architecture_type VARCHAR(100) NOT NULL,
    description TEXT NOT NULL,
    supports_gpu BOOLEAN NOT NULL DEFAULT FALSE,
    avg_pesq DOUBLE PRECISION,
    avg_stoi DOUBLE PRECISION,
    avg_si_snr_db DOUBLE PRECISION,
    avg_time_ms DOUBLE PRECISION,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO denoising_models (
    code, display_name, architecture_type, description,
    supports_gpu, avg_pesq, avg_stoi, avg_si_snr_db, avg_time_ms, is_active
) VALUES
    (
        'unet',
        'SimpleUNet (STFT Spectrogram)',
        'Deep Convolutional Encoder-Decoder (PyTorch)',
        'Свёрточная нейросеть U-Net с skip-connections, обученная на логарифмических спектрограммах (L1 + 0.5*SI-SNR). Лучшее перцептивное качество (PESQ).',
        TRUE, 1.415, 0.797, -1.52, 79.1, TRUE
    ),
    (
        'rnnoise',
        'RNNoise (GRU Hybrid DSP)',
        'Recurrent Neural Network (GRU + DSP)',
        'Лёгкая гибридная рекуррентная сеть для шумоподавления в реальном времени на CPU. Лучшие показатели разборчивости (STOI) и отношения сигнал/шум (SI-SNR).',
        FALSE, 1.249, 0.811, 3.48, 115.8, TRUE
    ),
    (
        'noisereduce',
        'NoiseReduce (Spectral Gating)',
        'Adaptive Spectral Subtraction (DSP)',
        'Классический алгоритм спектрального вычитания с адаптивной оценкой шумового профиля. Максимальная скорость обработки на CPU.',
        FALSE, 1.312, 0.800, 3.01, 48.0, TRUE
    )
ON CONFLICT (code) DO UPDATE SET
    display_name = EXCLUDED.display_name,
    architecture_type = EXCLUDED.architecture_type,
    description = EXCLUDED.description,
    supports_gpu = EXCLUDED.supports_gpu,
    avg_pesq = EXCLUDED.avg_pesq,
    avg_stoi = EXCLUDED.avg_stoi,
    avg_si_snr_db = EXCLUDED.avg_si_snr_db,
    avg_time_ms = EXCLUDED.avg_time_ms,
    is_active = EXCLUDED.is_active;

ALTER TABLE audio_jobs
    DROP CONSTRAINT IF EXISTS fk_audio_jobs_model_code;

ALTER TABLE audio_jobs
    ADD CONSTRAINT fk_audio_jobs_model_code
    FOREIGN KEY (model_name) REFERENCES denoising_models(code);

CREATE INDEX IF NOT EXISTS idx_audio_jobs_status ON audio_jobs(status);
CREATE INDEX IF NOT EXISTS idx_audio_jobs_created_at ON audio_jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events(job_id, created_at);
