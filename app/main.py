"""Сервис прогнозирования оттока клиентов банка (FastAPI).

Эндпоинты:
    GET  /health         - жив ли сервис и загружена ли модель
    GET  /model          - версия модели, порог, список признаков
    POST /predict        - прогноз для одного клиента
    POST /predict/batch  - прогноз для списка клиентов
    GET  /metrics        - метрики для Prometheus (задержка, ошибки, прогнозы)
    GET  /docs           - интерактивная документация Swagger

Каждый прогноз пишется строкой JSON в logs/predictions.jsonl: входные
признаки, вероятность, решение, задержка, версия модели. По этому логу
считается дрейф данных (пункт 7).
"""
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models/serving"))  # champion из MLflow (src/promote.py)
LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-service")

# --------------------------------------------------------------------------
# Модель
# --------------------------------------------------------------------------
model = joblib.load(MODEL_DIR / "model.pkl")
meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))
THRESHOLD = float(meta["threshold"])
FEATURES = meta["features"]
MODEL_VERSION = str(meta.get("model_version", "unknown"))
log.info("Модель загружена: версия %s, порог %.3f", MODEL_VERSION, THRESHOLD)

# --------------------------------------------------------------------------
# Метрики Prometheus
# --------------------------------------------------------------------------
REQUESTS = Counter("churn_http_requests_total", "HTTP-запросы",
                   ["method", "endpoint", "status"])
LATENCY = Histogram("churn_http_request_duration_seconds", "Время обработки запроса",
                    ["endpoint"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("churn_predictions_total", "Прогнозы по классам", ["prediction"])
PROBABILITY = Histogram("churn_probability", "Распределение предсказанной вероятности оттока",
                        buckets=[i / 10 for i in range(1, 11)])
MODEL_INFO = Gauge("churn_model_info", "Загруженная модель", ["version"])
MODEL_INFO.labels(version=MODEL_VERSION).set(1)


# --------------------------------------------------------------------------
# Схемы запроса и ответа
# --------------------------------------------------------------------------
class Customer(BaseModel):
    """Данные клиента. Имена полей API -> столбцы датасета (см. COLUMN_MAP)."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
        "tenure": 2, "balance": 0.0, "num_of_products": 1, "has_credit_card": 1,
        "is_active_member": 1, "estimated_salary": 101348.88,
    }})

    credit_score: int = Field(ge=0, le=1000, description="Кредитный рейтинг")
    geography: Literal["France", "Germany", "Spain"]
    gender: Literal["Female", "Male"]
    age: int = Field(ge=18, le=120)
    tenure: int = Field(ge=0, le=100, description="Лет клиентом банка")
    balance: float = Field(ge=0)
    num_of_products: int = Field(ge=1, le=10)
    has_credit_card: Literal[0, 1]
    is_active_member: Literal[0, 1]
    estimated_salary: float = Field(ge=0)


COLUMN_MAP = {
    "credit_score": "CreditScore", "geography": "Geography", "gender": "Gender",
    "age": "Age", "tenure": "Tenure", "balance": "Balance",
    "num_of_products": "Num Of Products", "has_credit_card": "Has Credit Card",
    "is_active_member": "Is Active Member", "estimated_salary": "Estimated Salary",
}


class Prediction(BaseModel):
    request_id: str
    churn_probability: float
    churn: bool
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    customers: List[Customer] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: List[Prediction]


# --------------------------------------------------------------------------
# Приложение
# --------------------------------------------------------------------------
app = FastAPI(title="Bank Churn Prediction", version=MODEL_VERSION,
              description="Прогноз оттока клиентов банка. ДЗ 2 по MLOps.")
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Считает задержку и статус каждого запроса (кроме самого /metrics)."""
    path = request.url.path
    if path.startswith("/metrics"):
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Маршрут из шаблона, чтобы не плодить метки на каждый URL. Служебные
        # маршруты FastAPI (/docs, /openapi.json) шаблон не сохраняют, для них
        # берём путь; "unmatched" остаётся только для несуществующих адресов.
        route = request.scope.get("route")
        if route is not None:
            endpoint = route.path
        elif status == 404:
            endpoint = "unmatched"
        else:
            endpoint = path
        LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
        REQUESTS.labels(method=request.method, endpoint=endpoint, status=str(status)).inc()


def _predict(customers: List[Customer]) -> List[Prediction]:
    start = time.perf_counter()
    frame = pd.DataFrame([{COLUMN_MAP[k]: v for k, v in c.model_dump().items()} for c in customers])
    try:
        proba = model.predict_proba(frame[FEATURES])[:, 1]
    except Exception as exc:  # ошибка модели -> 500, но с понятным текстом и в логе
        log.exception("Ошибка модели")
        raise HTTPException(status_code=500, detail=f"Model error: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000

    results, lines = [], []
    now = datetime.now(timezone.utc).isoformat()
    for customer, p in zip(customers, proba):
        pred = Prediction(request_id=uuid.uuid4().hex, churn_probability=round(float(p), 6),
                          churn=bool(p >= THRESHOLD), threshold=THRESHOLD,
                          model_version=MODEL_VERSION)
        results.append(pred)
        PREDICTIONS.labels(prediction=str(int(pred.churn))).inc()
        PROBABILITY.observe(pred.churn_probability)
        lines.append(json.dumps({
            "timestamp": now, "request_id": pred.request_id,
            "model_version": MODEL_VERSION, "features": customer.model_dump(),
            "churn_probability": pred.churn_probability, "churn": pred.churn,
            "latency_ms": round(latency_ms / len(customers), 3),
        }, ensure_ascii=False))
    with PREDICTION_LOG.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/model")
def model_info():
    return {"model_version": MODEL_VERSION, "threshold": THRESHOLD, "features": FEATURES,
            "mlflow_run_id": meta.get("mlflow_run_id")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _predict([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    return BatchResponse(predictions=_predict(request.customers))
