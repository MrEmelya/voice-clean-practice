# Инструкция по развёртыванию (Deployment Guide)

В данном документе описано развёртывание платформы **Voice Cleanse** с использованием Docker Compose (рекомендуемый способ) и локальный запуск для разработки и тестирования.

---

## 1. Требования к окружению

- **Docker Engine** 24+ и **Docker Compose v2** (`docker compose version`)
- Свободные порты:
  - `8000` — HTTP API (`api-service`, Swagger UI)
  - `5432` — PostgreSQL 16
  - `5672` — RabbitMQ AMQP
  - `15672` — RabbitMQ Management UI
- *(Опционально)* Веса обученной модели `U-Net` (`best_model.pth`), помещённые в `./data/checkpoints/best_model.pth`. Если файл весов отсутствует, `process_unet` автоматически использует fallback на спектральную фильтрацию, чтобы сервис оставался работоспособным.

---

## 2. Подготовка конфигурации

Скопируйте шаблон `.env.example` в `.env`:

```bash
cp .env.example .env
```

Основные переменные окружения:

| Переменная | Значение по умолчанию | Назначение |
|---|---|---|
| `POSTGRES_DB` | `voice_cleanse` | Имя базы данных PostgreSQL |
| `POSTGRES_USER` | `voice_user` | Пользователь БД |
| `POSTGRES_PASSWORD` | `voice_pass` | Пароль БД |
| `DATABASE_URL` | `postgresql://voice_user:voice_pass@postgres:5432/voice_cleanse` | Строка подключения для сервисов |
| `RABBITMQ_URL` | `amqp://guest:guest@rabbitmq:5672/%2F` | AMQP-строка подключения |
| `DATA_DIR` | `/data` | Корневая директория для загрузок, результатов и чекпоинтов |
| `UNET_WEIGHTS_PATH` | `/data/checkpoints/best_model.pth` | Путь к весам `SimpleUNet` |
| `API_PORT` | `8000` | Внешний порт FastAPI-сервиса |

---

## 3. Запуск в Docker Compose

1. Соберите образы и запустите стек в фоновом режиме:
   ```bash
   docker compose up --build -d
   ```
2. Порядок автоматической инициализации:
   - Запускается `postgres` и проходит healthcheck (`pg_isready`).
   - Запускается контейнер `flyway` (`flyway/flyway:10-alpine`) и применяет миграции `V1__init_schema.sql` и `V2__add_models_catalog_and_indexes.sql`.
   - Запускается `rabbitmq` и проходит healthcheck (`rabbitmq-diagnostics -q ping`).
   - После успешного завершения `flyway` и готовности `postgres`/`rabbitmq` стартуют `api-service` и `audio-worker`.

3. Проверка состояния контейнеров и логов миграций:
   ```bash
   docker compose ps
   docker compose logs flyway
   docker compose logs -f api-service audio-worker
   ```

4. Проверка применённых миграций Flyway в PostgreSQL:
   ```bash
   docker compose exec postgres psql -U voice_user -d voice_cleanse -c "SELECT installed_rank, version, description, success FROM flyway_schema_history;"
   ```

5. Проверка работоспособности API:
   ```bash
   curl http://localhost:8000/health
   ```
   Ожидаемый ответ:
   ```json
   {"status": "ok", "database": true}
   ```

---

## 4. Запуск автотестов локально (без Docker)

Для проверки логики DSP/ML, сериализации сообщений RabbitMQ, обработки задач воркером и структуры миграций Flyway выполните:

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют:
- прямой проход нейросети `SimpleUNet` на тензоре спектрограммы `(1, 1, 257, 187)`;
- полный цикл очистки WAV-файла через `SimpleUNet` + деэссер и расчёт метрики `SI-SNR`;
- сериализацию/десериализацию `DenoiseTaskMessage` и `DenoiseResultMessage`;
- обработку задачи воркером (`PROCESSING` → `COMPLETED` и публикацию события результата, а также ветку `FAILED` при отсутствии входного файла);
- наличие и порядок SQL-файлов миграций Flyway.

---

## 5. Остановка и очистка

- Остановка сервисов с сохранением данных БД и аудиофайлов:
  ```bash
  docker compose down
  ```
- Полная очистка включая тома PostgreSQL и RabbitMQ:
  ```bash
  docker compose down -v
  ```
