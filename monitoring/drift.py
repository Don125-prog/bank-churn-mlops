"""Отслеживание дрейфа данных и решение о переобучении.

Сравнивает признаки клиентов из лога сервиса (logs/predictions.jsonl) с
обучающей выборкой (data/processed/train.csv) с помощью Evidently и выносит
решение по правилам из params.yaml -> monitoring:

    RETRAIN  - доля признаков с дрейфом >= drift_share_retrain
               ИЛИ дрейф ключевого признака + доля прогнозов "уйдёт" вне нормы
    WARNING  - дрейф хотя бы одного ключевого признака
               ИЛИ доля прогнозов "уйдёт" вне нормы
    OK       - иначе
    INSUFFICIENT_DATA - прогнозов меньше min_samples

Код возврата: 0 - OK, 1 - WARNING, 2 - RETRAIN, 3 - мало данных.
Его можно использовать в автоматизации (cron, CI, Airflow).

Запуск:
    python -m monitoring.drift                 # последние 1000 прогнозов
    python -m monitoring.drift --last 2000

Результаты: reports/drift_report.html (отчёт Evidently),
            reports/drift_summary.json (решение и причины).
"""
import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from evidently import ColumnMapping  # noqa: E402
from evidently.metric_preset import DataDriftPreset  # noqa: E402
from evidently.report import Report  # noqa: E402

API_TO_COLUMN = {
    "credit_score": "CreditScore", "geography": "Geography", "gender": "Gender",
    "age": "Age", "tenure": "Tenure", "balance": "Balance",
    "num_of_products": "Num Of Products", "has_credit_card": "Has Credit Card",
    "is_active_member": "Is Active Member", "estimated_salary": "Estimated Salary",
}
NUMERICAL = ["CreditScore", "Age", "Tenure", "Balance", "Num Of Products", "Estimated Salary"]
CATEGORICAL = ["Geography", "Gender", "Has Credit Card", "Is Active Member"]
EXIT_CODES = {"OK": 0, "WARNING": 1, "RETRAIN": 2, "INSUFFICIENT_DATA": 3}


def load_log(path, last):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[-last:]
    features = pd.DataFrame([r["features"] for r in rows]).rename(columns=API_TO_COLUMN)
    meta = pd.DataFrame([{k: r[k] for k in ("timestamp", "churn", "model_version")} for r in rows])
    return features, meta


def run_evidently(reference, current, html_path):
    # Wasserstein (числовые) и Jensen-Shannon (категориальные) мало зависят от
    # размера выборки, в отличие от p-value тестов, которые на больших выборках
    # срабатывают на любые мелкие различия. Порог 0.1 - значение по умолчанию.
    report = Report(metrics=[DataDriftPreset(num_stattest="wasserstein",
                                             cat_stattest="jensenshannon")])
    mapping = ColumnMapping(numerical_features=NUMERICAL, categorical_features=CATEGORICAL,
                            target=None, prediction=None)
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    report.save_html(str(html_path))
    by_column = {}
    for m in report.as_dict()["metrics"]:
        if "drift_by_columns" in m["result"]:
            for col, r in m["result"]["drift_by_columns"].items():
                by_column[col] = {"drift": bool(r["drift_detected"]),
                                  "score": round(float(r["drift_score"]), 4),
                                  "test": r["stattest_name"]}
    return by_column


def decide(by_column, churn_rate, n, cfg):
    if n < cfg["min_samples"]:
        return "INSUFFICIENT_DATA", [f"прогнозов {n} < {cfg['min_samples']}"]
    drifted = [c for c, r in by_column.items() if r["drift"]]
    share = len(drifted) / len(by_column)
    key_drifted = [c for c in drifted if c in cfg["key_features"]]
    exp, tol = cfg["predicted_churn_rate"]["expected"], cfg["predicted_churn_rate"]["tolerance"]
    rate_bad = abs(churn_rate - exp) > tol

    reasons = []
    if share >= cfg["drift_share_retrain"]:
        reasons.append(f"дрейф в {len(drifted)} из {len(by_column)} признаков "
                       f"({share:.0%} >= {cfg['drift_share_retrain']:.0%})")
    if key_drifted:
        reasons.append(f"дрейф ключевых признаков: {', '.join(key_drifted)}")
    if rate_bad:
        reasons.append(f"доля прогнозов 'уйдёт' {churn_rate:.1%} вне нормы "
                       f"{exp - tol:.0%}-{exp + tol:.0%}")

    if share >= cfg["drift_share_retrain"] or (key_drifted and rate_bad):
        return "RETRAIN", reasons
    if key_drifted or rate_bad:
        return "WARNING", reasons
    return "OK", reasons or ["существенного дрейфа нет"]


def main():
    ap = argparse.ArgumentParser(description="Дрейф данных и решение о переобучении")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--last", type=int, default=1000, help="сколько последних прогнозов анализировать")
    args = ap.parse_args()

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    cfg = params["monitoring"]
    reference = pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv")[NUMERICAL + CATEGORICAL]
    current, meta = load_log(args.log, args.last)
    current = current[NUMERICAL + CATEGORICAL]
    churn_rate = float(meta["churn"].mean()) if len(meta) else 0.0

    Path("reports").mkdir(exist_ok=True)
    by_column = run_evidently(reference, current, "reports/drift_report.html") if len(current) else {}
    decision, reasons = decide(by_column, churn_rate, len(current), cfg)

    summary = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "reasons": reasons,
        "n_predictions": len(current),
        "period": [meta["timestamp"].min(), meta["timestamp"].max()] if len(meta) else None,
        "model_versions": sorted(meta["model_version"].astype(str).unique().tolist()) if len(meta) else [],
        "predicted_churn_rate": round(churn_rate, 4),
        "drifted_features": [c for c, r in by_column.items() if r["drift"]],
        "features": by_column,
    }
    json.dump(summary, open("reports/drift_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"Прогнозов: {len(current)}, доля 'уйдёт': {churn_rate:.1%}")
    for col, r in sorted(by_column.items(), key=lambda kv: -kv[1]["score"]):
        mark = "ДРЕЙФ" if r["drift"] else "  -  "
        key = "*" if col in cfg["key_features"] else " "
        print(f"  {mark} {key} {col:<18} {r['test']:<22} {r['score']:.3f}")
    print(f"\nРешение: {decision}")
    for r in reasons:
        print(f"  - {r}")
    print("\nОтчёт: reports/drift_report.html")
    sys.exit(EXIT_CODES[decision])


if __name__ == "__main__":
    main()
