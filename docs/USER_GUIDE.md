# Руководство пользователя (User Guide)

Платформа **Voice Cleanse** предоставляет REST API для асинхронной очистки голосовых записей (`.wav`) от фонового шума, вздохов, цоканья и избыточных сибилянтов.

---

## 1. Доступные интерфейсы

- **Swagger UI (интерактивная веб-документация API)**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **RabbitMQ Management UI (мониторинг очередей)**: `http://localhost:15672` (`guest` / `guest`)

---

## 2. Выбор модели очистки речи

Перед отправкой файла можно получить список доступных моделей и их эталонные характеристики:

```bash
curl http://localhost:8000/api/v1/models
```

Рекомендации по выбору параметра `model_name`:
- **`unet`** — свёрточная нейросеть на спектрограммах. Лучшее субъективное восприятие (`PESQ = 1.415`), частично подавляет нестационарные звуки (вздохи, цоканье). Подходит для постобработки.
- **`rnnoise`** — лёгкая рекуррентная сеть (GRU). Лучшая разборчивость (`STOI = 0.811`) и отношение сигнал/шум (`SI-SNR = +3.48 дБ`). Подходит для потоковой и CPU-обработки речи.
- **`noisereduce`** — адаптивное спектральное вычитание. Самая быстрая обработка (`48.0 мс` на 3-секундный фрагмент), оптимальна для удаления стационарного фона.

Дополнительные параметры:
- `apply_deesser` (`true` / `false`, по умолчанию `true`) — включает подавление высокочастотных шипящих (2–10 кГц).
- `deesser_threshold` (`0.0 < threshold <= 1.0`, по умолчанию `0.3`) — порог срабатывания деэссера.

---

## 3. Пошаговый сценарий работы

### Шаг 1. Отправка аудиофайла на очистку

Через `curl`:
```bash
curl -X POST "http://localhost:8000/api/v1/jobs" \
  -F "file=@noisy_sample.wav" \
  -F "model_name=unet" \
  -F "apply_deesser=true" \
  -F "deesser_threshold=0.3"
```

*(Опционально)* Можно приложить эталонный чистый файл `reference_file` для автоматического расчёта `PESQ`, `STOI` и `SI-SNR`:
```bash
curl -X POST "http://localhost:8000/api/v1/jobs" \
  -F "file=@noisy_sample.wav" \
  -F "reference_file=@clean_reference.wav" \
  -F "model_name=rnnoise"
```

Сервис мгновенно вернёт `202 Accepted` с идентификатором задачи:
```json
{
  "job_id": "a7f3e210-4b9a-4f4c-9f22-1b8d3c9f1001",
  "status": "QUEUED",
  "model_name": "unet",
  "status_url": "/api/v1/jobs/a7f3e210-4b9a-4f4c-9f22-1b8d3c9f1001",
  "download_url": "/api/v1/jobs/a7f3e210-4b9a-4f4c-9f22-1b8d3c9f1001/download"
}
```

### Шаг 2. Проверка статуса, метрик и истории событий

```bash
curl http://localhost:8000/api/v1/jobs/a7f3e210-4b9a-4f4c-9f22-1b8d3c9f1001
```

Жизненный цикл статуса задачи:
1. `PENDING` — запись создана в PostgreSQL.
2. `QUEUED` — сообщение отправлено в очередь RabbitMQ `audio.denoise.tasks`.
3. `PROCESSING` — `audio-worker` принял задачу и выполняет очистку.
4. `COMPLETED` — очищенный файл сохранён, метрики записаны, событие отправлено в `audio.denoise.results`.
5. `FAILED` — произошла ошибка; сообщение перемещено в Dead Letter Queue (`audio.denoise.dlq`), текст ошибки доступен в поле `error_message`.

### Шаг 3. Скачивание очищенного WAV-файла

Когда статус стал `COMPLETED`:
```bash
curl -o cleaned_output.wav \
  http://localhost:8000/api/v1/jobs/a7f3e210-4b9a-4f4c-9f22-1b8d3c9f1001/download
```

---

## 4. Просмотр списка всех задач

```bash
curl "http://localhost:8000/api/v1/jobs?limit=20&status=COMPLETED"
```
