FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY services/api_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY shared /app/shared
COPY services/api_service /app/services/api_service

EXPOSE 8000

CMD ["uvicorn", "services.api_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
