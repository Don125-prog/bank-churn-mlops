"""Генератор нагрузки на сервис: имитирует поток клиентов.

Берёт реальных клиентов из тестовой выборки и отправляет их в /predict.
Часть запросов можно сделать невалидными (проверка доли ошибок 4xx на
дашборде), а режим --drift искажает данные, имитируя смену клиентской базы
(для демонстрации отслеживания дрейфа).

Примеры:
    python -m monitoring.load_test                      # 500 запросов, ~10 в секунду
    python -m monitoring.load_test --n 2000 --rps 20
    python -m monitoring.load_test --invalid 0.1        # 10% невалидных запросов
    python -m monitoring.load_test --drift              # клиенты "из другого сегмента"
"""
import argparse
import random
import time

import pandas as pd
import requests

COLUMN_MAP = {
    "CreditScore": "credit_score", "Geography": "geography", "Gender": "gender",
    "Age": "age", "Tenure": "tenure", "Balance": "balance",
    "Num Of Products": "num_of_products", "Has Credit Card": "has_credit_card",
    "Is Active Member": "is_active_member", "Estimated Salary": "estimated_salary",
}


def load_customers(path):
    df = pd.read_csv(path).rename(columns=COLUMN_MAP)
    return df[list(COLUMN_MAP.values())].to_dict(orient="records")


def apply_drift(c, rng):
    """Сдвиг клиентской базы: клиенты старше, чаще из Германии, менее активны,
    с большими балансами. Такие изменения должен поймать детектор дрейфа."""
    c = dict(c)
    c["age"] = int(min(c["age"] + rng.randint(5, 15), 92))
    c["balance"] = round(c["balance"] * rng.uniform(1.2, 1.6) + rng.uniform(0, 30000), 2)
    if rng.random() < 0.5:
        c["geography"] = "Germany"
    if rng.random() < 0.4:
        c["is_active_member"] = 0
    c["credit_score"] = int(max(350, c["credit_score"] - rng.randint(0, 80)))
    return c


def make_invalid(c, rng):
    c = dict(c)
    kind = rng.choice(["geography", "age", "missing"])
    if kind == "geography":
        c["geography"] = "Italy"
    elif kind == "age":
        c["age"] = 7
    else:
        c.pop("balance")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data/processed/test.csv")
    ap.add_argument("--n", type=int, default=500, help="число запросов")
    ap.add_argument("--rps", type=float, default=10, help="запросов в секунду")
    ap.add_argument("--invalid", type=float, default=0.02, help="доля невалидных запросов")
    ap.add_argument("--drift", action="store_true", help="искажать данные (имитация дрейфа)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    customers = load_customers(args.data)
    stats = {"ok": 0, "churn": 0, "4xx": 0, "5xx": 0, "conn_error": 0}
    pause = 1.0 / args.rps if args.rps > 0 else 0
    started = time.time()

    for i in range(args.n):
        c = rng.choice(customers)
        if args.drift:
            c = apply_drift(c, rng)
        if rng.random() < args.invalid:
            c = make_invalid(c, rng)
        try:
            r = requests.post(f"{args.url}/predict", json=c, timeout=5)
            if r.status_code == 200:
                stats["ok"] += 1
                stats["churn"] += int(r.json()["churn"])
            elif r.status_code < 500:
                stats["4xx"] += 1
            else:
                stats["5xx"] += 1
        except requests.RequestException:
            stats["conn_error"] += 1
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{args.n} отправлено, {stats}")
        time.sleep(pause)

    share = stats["churn"] / max(stats["ok"], 1)
    print(f"\nГотово за {time.time() - started:.0f} с: {stats}")
    print(f"Доля прогнозов 'уйдёт': {share:.1%}")


if __name__ == "__main__":
    main()
