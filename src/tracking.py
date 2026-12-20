"""Общие функции для MLflow.

Хранилище по умолчанию - локальный SQLite (mlflow.db в корне проекта),
артефакты - папка mlruns/. Другой сервер можно задать переменной окружения
MLFLOW_TRACKING_URI. Интерфейс: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
import subprocess

import mlflow
import yaml

EXPERIMENT_NAME = "bank-churn"
MODEL_NAME = "bank-churn"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def setup(experiment_name=EXPERIMENT_NAME):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(experiment_name)


def flatten(d, prefix=""):
    """{'model': {'max_depth': 5}} -> {'model.max_depth': 5}"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty():
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                      stderr=subprocess.DEVNULL, text=True)
        return bool(out.strip())
    except Exception:
        return None


def data_md5(dvc_file="data/raw/bank_churn.csv.dvc"):
    """Хеш версии данных из указателя DVC: связывает run MLflow с версией данных."""
    try:
        meta = yaml.safe_load(open(dvc_file, encoding="utf-8"))
        return meta["outs"][0]["md5"]
    except Exception:
        return "unknown"


def lineage_tags():
    """Теги, по которым любой run можно связать с версией кода и данных."""
    return {
        "git_commit": git_commit(),
        "git_dirty": str(git_dirty()),
        "data_md5": data_md5(),
    }
