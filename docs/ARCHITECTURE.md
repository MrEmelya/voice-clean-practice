# Архитектура системы (Architecture Overview)

## 1. Общие принципы

Проект построен как распределённая система из двух независимых приложений на Python, взаимодействующих асинхронно через брокер сообщений **RabbitMQ** и использующих общую реляционную базу данных **PostgreSQL** под управлением системы миграций **Flyway**.

### Компоненты системы

1. **`api-service` (`services/api_service/app.py`)**
   - HTTP REST API на базе FastAPI.
   - Принимает WAV-файлы, сохраняет их на общий том (`/data/uploads`), создаёт запись в `audio_jobs` и публикует событие `DenoiseTaskMessage` в RabbitMQ.
   - В отдельном фоновом потоке (`ResultConsumerThread`) подписан на очередь `audio.denoise.results`, принимая обратные уведомления от воркера и фиксируя событие `RESULT_EVENT_RECEIVED` в `job_events`.

2. **`audio-worker` (`services/audio_worker/worker.py`)**
   - Независимый фоновый обработчик (Consumer).
   - Подписан на очередь `audio.denoise.tasks` с `prefetch_count=1` и ручным подтверждением (`basic_ack` / `basic_nack`).
   - Загружает входной WAV, запускает выбранный алгоритм (`unet`, `rnnoise` или `noisereduce`) из `shared/audio_dsp.py`, применяет деэссер (`2–10 кГц`), вычисляет метрики и сохраняет результат в `/data/results`.
   - Записывает метрики в `audio_metrics`, переводит задачу в статус `COMPLETED` (или `FAILED`) и публикует событие `DenoiseResultMessage` в `audio.denoise.results`.

3. **PostgreSQL 16 + Flyway 10 (`migrations/sql/`)**
   - Миграция `V1__init_schema.sql` создаёт таблицы `audio_jobs`, `audio_metrics`, `job_events`.
   - Миграция `V2__add_models_catalog_and_indexes.sql` добавляет таблицу-справочник `denoising_models` (с эталонными метриками из отчёта), столбец `deesser_threshold`, внешний ключ и индексы для быстрой выборки по статусу и времени создания.

4. **RabbitMQ 3.13 (`shared/messaging.py`)**
   - Direct Exchange `voice.denoise`:
     - `denoise.task` → очередь `audio.denoise.tasks` (durable, с привязкой к `x-dead-letter-exchange: voice.denoise.dlx`).
     - `denoise.result` → очередь `audio.denoise.results` (durable).
   - Fanout Exchange `voice.denoise.dlx` → очередь `audio.denoise.dlq` для сообщений, завершившихся с ошибкой (`basic_nack(requeue=False)`).

---

## 2. Граф связей компонентов

```mermaid
flowchart TB
    subgraph ClientLayer["Клиентский уровень"]
        User["Пользователь / HTTP-клиент"]
    end

    subgraph AppLayer["Приложения (Python)"]
        API["api-service (Producer + Result Consumer)"]
        Worker["audio-worker (Task Consumer + Result Producer)"]
        DSP["shared/audio_dsp.py (UNet / RNNoise / NoiseReduce / De-esser)"]
        Worker --> DSP
    end

    subgraph BrokerLayer["Асинхронный обмен (RabbitMQ)"]
        ExMain["Exchange: voice.denoise (direct)"]
        QTasks["Queue: audio.denoise.tasks"]
        QResults["Queue: audio.denoise.results"]
        ExDLX["Exchange: voice.denoise.dlx (fanout)"]
        QDLQ["Queue: audio.denoise.dlq"]

        ExMain -->|routing: denoise.task| QTasks
        ExMain -->|routing: denoise.result| QResults
        QTasks -.->|dead-letter| ExDLX
        ExDLX --> QDLQ
    end

    subgraph DataLayer["Хранение и миграции"]
        Flyway["Flyway 10 (V1, V2 SQL)"]
        PG[("PostgreSQL 16")]
        Disk[("Volume /data (uploads, results, checkpoints)")]
        Flyway -->|migrate| PG
    end

    User --> API
    API -->|publish task| ExMain
    QTasks -->|consume| Worker
    Worker -->|publish result| ExMain
    QResults -->|consume| API
    API <--> PG
    Worker <--> PG
    API --> Disk
    Worker <--> Disk
```

---

## 3. Диаграмма состояний задачи очистки аудио

```mermaid
stateDiagram-v2
    [*] --> PENDING : INSERT audio_jobs (api-service)
    PENDING --> QUEUED : Publish to audio.denoise.tasks
    PENDING --> FAILED : RabbitMQ publish error
    QUEUED --> PROCESSING : Worker consumed task
    PROCESSING --> COMPLETED : Audio denoised & metrics saved
    PROCESSING --> FAILED : Exception -> nack to DLQ
    COMPLETED --> [*]
    FAILED --> [*]
```
