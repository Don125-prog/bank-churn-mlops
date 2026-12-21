"""Выкатка новой версии модели: champion / challenger.

Сравнивает только что обученную версию (models/model_meta.json, после
dvc repro) с текущей рабочей версией - алиасом "champion" в MLflow Model
Registry - на одном и том же тесте. Новая версия становится champion,
только если она не хуже текущей больше чем на допуск из params.yaml ->
promotion. Затем champion экспортируется в models/serving/, откуда его
берёт Docker-образ сервиса. Отклонённая версия остаётся в реестре, но в
сервис не попадает.

    python -m src.promote             # решение о выкатке новой версии
    python -m src.promote --force     # выкатить без сравнения
    python -m src.promote --rollback  # вернуть предыдущего champion

Код возврата: 0 - выкачена (или откат выполнен), 1 - отклонена.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import tracking

SERVING_DIR = Path("models/serving")


def get_alias(client, alias):
    try:
        return client.get_model_version_by_alias(tracking.MODEL_NAME, alias)
    except MlflowException:
        return None


def run_info(client, version):
    run = client.get_run(version.run_id)
    m = run.data.metrics
    return {
        "version": int(version.version),
        "roc_auc": m.get("test_roc_auc"),
        "f1": m.get("test_at_threshold.f1"),
        "threshold": m.get("threshold"),
        "test_md5": run.data.tags.get("test_md5"),
        "run_id": version.run_id,
    }


def export(client, version):
    """Выгружает версию из реестра в models/serving/ для Docker-образа."""
    info = run_info(client, version)
    model = mlflow.sklearn.load_model(f"models:/{tracking.MODEL_NAME}/{version.version}")
    SERVING_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, SERVING_DIR / "model.pkl")
    features = json.load(open("models/model_meta.json", encoding="utf-8"))["features"]
    meta = {"threshold": info["threshold"], "features": features,
            "mlflow_run_id": info["run_id"], "model_version": info["version"]}
    json.dump(meta, open(SERVING_DIR / "model_meta.json", "w", encoding="utf-8"), indent=2)
    print(f"Экспортирована версия v{info['version']} -> {SERVING_DIR}/")


def set_champion(client, version, previous=None):
    if previous is not None and previous.version != version.version:
        client.set_registered_model_alias(tracking.MODEL_NAME, "previous", previous.version)
    client.set_registered_model_alias(tracking.MODEL_NAME, "champion", version.version)


def main():
    ap = argparse.ArgumentParser(description="Выкатка новой версии модели")
    ap.add_argument("--force", action="store_true", help="выкатить без сравнения")
    ap.add_argument("--rollback", action="store_true", help="вернуть предыдущего champion")
    args = ap.parse_args()

    tracking.setup()
    client = MlflowClient()
    champion = get_alias(client, "champion")

    if args.rollback:
        previous = get_alias(client, "previous")
        if previous is None:
            sys.exit("Нет предыдущей версии (алиас 'previous') для отката")
        set_champion(client, previous, previous=champion)
        export(client, previous)
        print(f"Откат: champion v{champion.version} -> v{previous.version}")
        return

    cfg = yaml.safe_load(open("params.yaml", encoding="utf-8"))["promotion"]
    new_version = json.load(open("models/model_meta.json", encoding="utf-8"))["model_version"]
    challenger = client.get_model_version(tracking.MODEL_NAME, str(new_version))
    new = run_info(client, challenger)
    print(f"Новая версия v{new['version']}: ROC-AUC {new['roc_auc']:.4f}, F1 {new['f1']:.4f}")

    if champion is None:
        print("Champion ещё нет: новая версия становится первой рабочей")
        promote = True
    elif int(champion.version) == new["version"]:
        print(f"v{new['version']} уже champion")
        export(client, champion)
        return
    else:
        old = run_info(client, champion)
        print(f"Champion   v{old['version']}: ROC-AUC {old['roc_auc']:.4f}, F1 {old['f1']:.4f}")
        if args.force:
            promote = True
            print("--force: сравнение пропущено")
        elif old["test_md5"] != new["test_md5"]:
            sys.exit("Версии оценены на разных тестовых выборках - сравнение некорректно. "
                     "Проверьте params.yaml -> split или используйте --force.")
        else:
            d_auc, d_f1 = new["roc_auc"] - old["roc_auc"], new["f1"] - old["f1"]
            print(f"Разница: ROC-AUC {d_auc:+.4f} (допуск -{cfg['max_roc_auc_drop']}), "
                  f"F1 {d_f1:+.4f} (допуск -{cfg['max_f1_drop']})")
            promote = d_auc >= -cfg["max_roc_auc_drop"] and d_f1 >= -cfg["max_f1_drop"]

    if promote:
        set_champion(client, challenger, previous=champion)
        export(client, challenger)
        print(f"РЕШЕНИЕ: v{new['version']} выкачена (champion). "
              f"Пересоберите сервис: docker compose up -d --build api")
    else:
        print(f"РЕШЕНИЕ: v{new['version']} отклонена, champion остаётся "
              f"v{champion.version}")
        sys.exit(1)


if __name__ == "__main__":
    main()
