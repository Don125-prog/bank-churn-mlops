"""Стадия evaluate: финальные метрики на отложенном тесте.

Тест не участвовал ни в обучении, ни в подборе порога и сохраняет реальное
соотношение классов, поэтому эти метрики - честная оценка того, как модель
будет работать на новых клиентах.

Метрики дописываются в тот же run MLflow, что создала стадия train.
"""
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src import tracking


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    target = params["data"]["target"]
    test = pd.read_csv(Path(params["data"]["processed_dir"]) / "test.csv")
    meta = json.load(open("models/model_meta.json", encoding="utf-8"))
    model = joblib.load("models/model.pkl")

    X, y = test[meta["features"]], test[target]
    proba = model.predict_proba(X)[:, 1]
    thr = meta["threshold"]

    report = {
        "test_size": int(len(y)),
        "test_churn_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "gini": float(2 * roc_auc_score(y, proba) - 1),
        "threshold": thr,
        "at_threshold": metrics_at(y, proba, thr),
        "at_0.5": metrics_at(y, proba, 0.5),
    }
    json.dump(report, open("reports/metrics.json", "w", encoding="utf-8"), indent=2)

    run_id = meta.get("mlflow_run_id")
    if run_id:
        tracking.setup()
        test_md5 = hashlib.md5(Path(params["data"]["processed_dir"], "test.csv").read_bytes()).hexdigest()
        with mlflow.start_run(run_id=run_id):
            # хеш теста: версии модели сравнимы, только если оценены на одном тесте
            mlflow.set_tag("test_md5", test_md5)
            flat = {f"test_{k}": v for k, v in tracking.flatten(report).items()
                    if isinstance(v, (int, float))}
            mlflow.log_metrics(flat)
            mlflow.log_artifact("reports/metrics.json")

    print(f"Тест: {report['test_size']} клиентов, отток {report['test_churn_rate']:.2%}")
    print(f"ROC-AUC {report['roc_auc']:.4f}  PR-AUC {report['pr_auc']:.4f}  Gini {report['gini']:.4f}")
    for name in ("at_threshold", "at_0.5"):
        m = report[name]
        t = thr if name == "at_threshold" else 0.5
        print(f"порог {t:.3f}: F1 {m['f1']:.4f}  precision {m['precision']:.4f}  "
              f"recall {m['recall']:.4f}  accuracy {m['accuracy']:.4f}")


if __name__ == "__main__":
    main()
