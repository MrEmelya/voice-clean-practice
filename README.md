# Voice Cleanse — Распознавание и устранение паразитных звуков в речи

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](https://www.postgresql.org/)
[![Flyway 10](https://img.shields.io/badge/Flyway-10-CC0200.svg)](https://flywaydb.org/)
[![RabbitMQ 3.13](https://img.shields.io/badge/RabbitMQ-3.13-FF6600.svg)](https://www.rabbitmq.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-UNet-EE4C2C.svg)](https://pytorch.org/)

Программно-исследовательский проект по очистке речевых аудиосигналов от паразитных звуков (фонового шума, вздохов, дыхания, цоканья и сибилянтов).  
Проект объединяет:
1. **Исследовательский ML/DSP-пайплайн** ([актуальный_распознавание_и_устранение_паразитных_звуков_в_речи_.py](актуальный_распознавание_и_устранение_паразитных_звуков_в_речи_.py), [Google Colab](https://colab.research.google.com/drive/1Rvdbj3W1AIW6G5HgNVTJDBE8JPQHLnTq?usp=sharing)) и отчёт по производственной практике ([Емельянов_Иван_Практика_23ист_адмо_624.docx](Емельянов_Иван_Практика_23ист_адмо_624.docx)).
2. **Микросервисную систему асинхронной очистки аудио**:
   - **`api-service`** (FastAPI) — приём аудиозадач, управление метаданными в PostgreSQL, публикация задач и приём результатов через RabbitMQ.
   - **`audio-worker`** (Python Worker) — фоновая обработка WAV-файлов моделями `U-Net`, `RNNoise`, `NoiseReduce` и деэссером, расчёт метрик (`PESQ`, `STOI`, `SI-SNR`).
   - **PostgreSQL + Flyway** — хранение задач, метрик, справочника моделей и версионирование схемы БД через SQL-миграции (`V1`, `V2`).
   - **RabbitMQ** — брокер сообщений с подтверждением доставки (`manual ack/nack`) и очередью недоставленных сообщений (`DLQ`).

---

## Содержание документации

- [Архитектура и схемы (Mermaid)](docs/ARCHITECTURE.md)
- [Инструкция по развёртыванию](docs/DEPLOYMENT.md)
- [Руководство пользователя](docs/USER_GUIDE.md)

---

## Результаты сравнительного исследования моделей

Эксперименты проведены на комбинированном датасете (`VoiceBank-DEMAND` + `NonverbalTTS` + `Mouth Clicks`, частота 16 кГц, STFT `n_fft=512`, `hop=256`) с последующим применением деэссера (подавление сибилянтов 2–10 кГц):

| Модель | Тип | PESQ ↑ | STOI ↑ | SI-SNR, дБ ↑ | Среднее время (3 с файл) ↓ | Оптимальный сценарий |
|---|---|---:|---:|---:|---:|---|
| **U-Net** (`unet`) | Свёрточная нейросеть (PyTorch) | **1.415** | 0.797 | -1.52 | 79.1 мс (GPU) | Студийная постобработка, естественность речи |
| **RNNoise** (`rnnoise`) | Рекуррентная сеть GRU + DSP | 1.249 | **0.811** | **+3.48** | 115.8 мс (CPU) | Системы реального времени, звонки, IoT |
| **NoiseReduce** (`noisereduce`) | Спектральное вычитание | 1.312 | 0.800 | +3.01 | **48.0 мс (CPU)** | Быстрая пакетная предобработка (ASR) |

---

## Архитектура системы (Mermaid)

```mermaid
flowchart LR
    Client["Клиент (Swagger / curl / UI)"] -->|POST /api/v1/jobs| API["api-service (FastAPI)"]
    Client -->|GET /api/v1/jobs/:id| API

    API -->|SQL read/write| PG[("PostgreSQL 16")]
    Flyway["Flyway 10 (Migrations V1..V2)"] -->|DDL + Seed| PG

    API -->|Publish DenoiseTaskMessage| RMQ_T["RabbitMQ: audio.denoise.tasks"]
    RMQ_T -->|Consume prefetch=1| Worker["audio-worker (ML/DSP)"]
    Worker -->|Publish DenoiseResultMessage| RMQ_R["RabbitMQ: audio.denoise.results"]
    RMQ_R -->|Consume async events| API
    RMQ_T -.->|nack requeue=false| DLQ["RabbitMQ: audio.denoise.dlq"]

    API -->|Save uploads| Vol[("Shared Volume /data")]
    Worker -->|Read WAV / Write cleaned WAV| Vol
    Worker -->|Update status & metrics| PG
```

---

## Схема базы данных (ER-диаграмма)

Схема БД управляется миграциями Flyway в каталоге [`migrations/sql/`](migrations/sql/):
- `V1__init_schema.sql` — таблицы `audio_jobs`, `audio_metrics`, `job_events`.
- `V2__add_models_catalog_and_indexes.sql` — каталог `denoising_models` с бенчмарками, параметр `deesser_threshold`, внешний ключ и индексы.

```mermaid
erDiagram
    denoising_models {
        varchar code PK
        varchar display_name
        varchar architecture_type
        text description
        boolean supports_gpu
        float avg_pesq
        float avg_stoi
        float avg_si_snr_db
        float avg_time_ms
        boolean is_active
        timestamptz created_at
    }

    audio_jobs {
        uuid id PK
        varchar original_filename
        text input_path
        text output_path
        text reference_clean_path
        varchar model_name FK
        boolean apply_deesser
        float deesser_threshold
        varchar status
        text error_message
        timestamptz created_at
        timestamptz updated_at
        timestamptz completed_at
    }

    audio_metrics {
        serial id PK
        uuid job_id FK
        float pesq
        float stoi
        float si_snr_db
        float processing_time_ms
        float duration_sec
        int sample_rate
        timestamptz created_at
    }

    job_events {
        bigserial id PK
        uuid job_id FK
        varchar event_type
        varchar source_service
        jsonb payload
        timestamptz created_at
    }

    denoising_models ||--o{ audio_jobs : "model_name"
    audio_jobs ||--o| audio_metrics : "has metrics"
    audio_jobs ||--o{ job_events : "audit trail"
```

---

## Асинхронное взаимодействие сервисов (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User as Пользователь
    participant API as api-service (FastAPI)
    participant DB as PostgreSQL (Flyway schema)
    participant MQ as RabbitMQ (voice.denoise)
    participant Worker as audio-worker (DSP/ML)

    User->>API: POST /api/v1/jobs (WAV + model_name)
    API->>DB: INSERT audio_jobs (PENDING) + job_events (JOB_CREATED)
    API->>MQ: Publish DenoiseTaskMessage -> audio.denoise.tasks
    API->>DB: UPDATE audio_jobs (QUEUED) + job_events (TASK_PUBLISHED)
    API-->>User: 202 Accepted (job_id, status_url)

    MQ->>Worker: Deliver DenoiseTaskMessage
    Worker->>DB: UPDATE audio_jobs (PROCESSING) + job_events (PROCESSING_STARTED)
    Worker->>Worker: Run UNet / RNNoise / NoiseReduce + De-esser
    Worker->>DB: INSERT audio_metrics + UPDATE audio_jobs (COMPLETED)
    Worker->>MQ: Publish DenoiseResultMessage -> audio.denoise.results
    Worker-->>MQ: basic_ack

    MQ->>API: Deliver DenoiseResultMessage (ResultConsumerThread)
    API->>DB: INSERT job_events (RESULT_EVENT_RECEIVED)
    API-->>MQ: basic_ack

    User->>API: GET /api/v1/jobs/{job_id}/download
    API-->>User: 200 OK (cleaned WAV)
```

---

## Быстрый старт (Docker Compose)

1. Скопируйте переменные окружения:
   ```bash
   cp .env.example .env
   ```
2. Запустите все сервисы (PostgreSQL, Flyway-миграции, RabbitMQ, `api-service`, `audio-worker`):
   ```bash
   docker compose up --build -d
   ```
3. Откройте интерактивную документацию Swagger UI:
   - API: `http://localhost:8000/docs`
   - RabbitMQ Management UI: `http://localhost:15672` (логин/пароль `guest` / `guest`)

Подробнее — в [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) и [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

---

## Структура проекта

```text
.
├── README.md                                  # Главная страница проекта (GitHub)
├── docker-compose.yml                         # Оркестрация Postgres, Flyway, RabbitMQ, API, Worker
├── .env.example                               # Шаблон переменных окружения
├── migrations/
│   ├── flyway.conf                            # Конфигурация Flyway
│   └── sql/
│       ├── V1__init_schema.sql                # Начальная схема БД
│       └── V2__add_models_catalog_and_indexes.sql # Каталог моделей, порог деэссера, индексы
├── shared/
│   ├── config.py                              # Конфигурация и пути
│   ├── db.py                                  # Репозиторий PostgreSQL
│   ├── messaging.py                           # Топология RabbitMQ и DTO событий
│   └── audio_dsp.py                           # SimpleUNet, RNNoise, NoiseReduce, De-esser, метрики
├── services/
│   ├── api_service/                           # Приложение 1: FastAPI REST-шлюз + Result Consumer
│   └── audio_worker/                          # Приложение 2: Фоновый воркер очистки аудио
├── docs/
│   ├── ARCHITECTURE.md                        # Подробная архитектура и Mermaid-диаграммы
│   ├── DEPLOYMENT.md                          # Инструкция по развёртыванию
│   └── USER_GUIDE.md                          # Руководство пользователя
├── tests/
│   └── test_pipeline_and_messaging.py         # Модульные и интеграционные тесты
├── актуальный_распознавание_и_устранение_паразитных_звуков_в_речи_.py
└── Емельянов_Иван_Практика_23ист_адмо_624.docx
```

## Автор и научный руководитель

- **Автор**: И. Ю. Емельянов, группа 23ИСТ(б)АДМО, Оренбургский государственный университет (ОГУ), 2026
- **Руководитель**: Д. Н. Селищев, старший преподаватель кафедры МЦТ
