# Образ сервиса прогнозирования оттока.
# Сборка из корня репозитория. В образ попадает champion из MLflow Registry,
# экспортированный в models/serving/ командой: python -m src.promote
#   docker build -t bank-churn-service .
#   docker run -p 8000:8000 bank-churn-service
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models \
    LOG_DIR=/app/logs

WORKDIR /app

# Зависимости отдельным слоем: при изменении кода не переустанавливаются
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# src/features.py нужен для загрузки модели: в ней собственные трансформеры
COPY src/__init__.py src/features.py src/
COPY app/ app/
COPY models/serving/model.pkl models/serving/model_meta.json models/

# Непривилегированный пользователь
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app/logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
