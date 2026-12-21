"""Обратная связь: реальное качество модели в продакшене.

Через какое-то время после прогноза банк узнаёт, ушёл ли клиент на самом
деле. Скрипт соединяет лог прогнозов сервиса (logs/predictions.jsonl) с
реальными исходами (logs/labels.csv) по request_id и:

1. считает качество модели на реальных данных - отдельно для каждой
   версии модели, которая делала прогнозы;
2. сравнивает его с порогами из params.yaml -> monitoring.performance и
   выносит решение OK / RETRAIN;
3. с флагом --export сохраняет размеченные данные в
   data/feedback/feedback.csv - они войдут в обучающую выборку при
   следующем dvc repro (файл хранится в git).

    python -m monitoring.feedback
    python -m monitoring.feedback --export

Код возврата: 0 - OK, 2 - RETRAIN, 3 - мало размеченных данных.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from monitoring.drift import API_TO_COLUMN

FEATURES = list(API_TO_COLUMN.values())
MIN_LABELED = 200   # меньше - метрики слишком шумные для решения


def load(log_path, labels_path):
    rows = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    preds = pd.DataFrame([{
        "request_id": r["request_id"], "model_version": str(r["model_version"]),
        "churn_probability": r["churn_probability"], "churn": int(r["churn"]),
        **{API_TO_COLUMN[k]: v for k, v in r["features"].items()},
    } for r in rows])
    labels = pd.read_csv(labels_path, dtype={"request_id": str})
    return preds.merge(labels, on="request_id", how="inner")


def quality(df):
    y, p, pred = df["churn_true"], df["churn_probability"], df["churn"]
    return {
        "n": int(len(df)),
        "churn_rate_true": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if y.nunique() > 1 else None,
        "f1": round(float(f1_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Качество модели на реальных исходах")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--labels", default="logs/labels.csv")
    ap.add_argument("--export", action="store_true",
                    help="сохранить размеченные данные в data/feedback/feedback.csv")
    args = ap.parse_args()

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    perf = params["monitoring"]["performance"]
    test_f1 = json.load(open("reports/metrics.json", encoding="utf-8"))["at_threshold"]["f1"]
    min_f1 = test_f1 - perf["max_f1_drop"]

    df = load(args.log, args.labels)
    print(f"Прогнозов с известным исходом: {len(df)}")

    results, decision, reasons = {}, "OK", []
    for version, part in sorted(df.groupby("model_version")):
        q = quality(part)
        results[version] = q
        print(f"  модель v{version}: n={q['n']}, реальный отток {q['churn_rate_true']:.1%}, "
              f"ROC-AUC {q['roc_auc']}, F1 {q['f1']:.4f} "
              f"(precision {q['precision']:.2f}, recall {q['recall']:.2f})")

    serving = json.load(open("models/serving/model_meta.json", encoding="utf-8"))["model_version"] \
        if Path("models/serving/model_meta.json").exists() else None
    current = results.get(str(serving)) if serving is not None else None
    if current is None and results:
        serving, current = list(results.items())[-1]
    if current is None or current["n"] < MIN_LABELED:
        decision, reasons = "INSUFFICIENT_DATA", [f"размеченных прогнозов рабочей модели меньше {MIN_LABELED}"]
    else:
        if current["roc_auc"] is not None and current["roc_auc"] < perf["min_roc_auc"]:
            reasons.append(f"ROC-AUC {current['roc_auc']:.4f} < {perf['min_roc_auc']}")
        if current["f1"] < min_f1:
            reasons.append(f"F1 {current['f1']:.4f} < {min_f1:.4f} (тест {test_f1:.4f} - {perf['max_f1_drop']})")
        decision = "RETRAIN" if reasons else "OK"
        reasons = reasons or [f"качество v{serving} в норме (ROC-AUC >= {perf['min_roc_auc']}, F1 >= {min_f1:.4f})"]

    print(f"\nРешение по рабочей модели v{serving}: {decision}")
    for r in reasons:
        print(f"  - {r}")

    Path("reports").mkdir(exist_ok=True)
    json.dump({"decision": decision, "reasons": reasons, "serving_version": serving,
               "by_version": results}, open("reports/feedback_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    if args.export:
        out = df[FEATURES + ["churn_true"]].rename(columns={"churn_true": params["data"]["target"]})
        out = out.drop_duplicates()
        path = Path(params["data"]["feedback_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
        print(f"\nРазмеченные данные: {len(out)} строк -> {path}")
        print("Дальше: dvc repro && python -m src.promote, затем git commit (новая версия feedback.csv)")

    sys.exit({"OK": 0, "RETRAIN": 2, "INSUFFICIENT_DATA": 3}[decision])


if __name__ == "__main__":
    main()
