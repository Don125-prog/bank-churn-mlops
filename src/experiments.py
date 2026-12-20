"""Серия экспериментов в MLflow.

Каждый эксперимент - это базовые параметры из params.yaml плюс изменения.
Для каждого считается кросс-валидация на train и записывается отдельный run
в MLflow. Тест здесь НЕ используется: выбор лучшей конфигурации по тесту был
бы ещё одной утечкой. Тест считается один раз, для финальной модели, в
стадии evaluate пайплайна DVC.

Запуск:
    python -m src.experiments            # все группы
    python -m src.experiments sampling   # одна группа

После запуска: mlflow ui --backend-store-uri sqlite:///mlflow.db
Лучшую конфигурацию переносим в params.yaml и выполняем dvc repro.
"""
import copy
import os
import sys
import time

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))

import mlflow
import yaml

from src import tracking
from src.train import cross_validate, load_train

SHALLOW = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05}

# Группы экспериментов: имя run -> изменения относительно params.yaml
EXPERIMENTS = {
    # Помогают ли SMOTE и аугментация вообще?
    "sampling": {
        "baseline":          {"augmentation": {"enabled": False}, "sampling": {"method": "none"}},
        "smote_only":        {"augmentation": {"enabled": False}, "sampling": {"method": "smote"}},
        "augment_only":      {"augmentation": {"enabled": True},  "sampling": {"method": "none"}},
        "augment_and_smote": {"augmentation": {"enabled": True},  "sampling": {"method": "smote"}},
    },
    # Сколько шума добавлять (с SMOTE)
    "noise": {
        f"noise_{lvl}": {"augmentation": {"enabled": True, "noise_level": lvl},
                         "sampling": {"method": "smote"}}
        for lvl in (0.01, 0.03, 0.05, 0.1)
    },
    # Аугментировать всех или только класс "ушёл"
    "augment_target": {
        "augment_all":      {"augmentation": {"enabled": True, "minority_only": False}},
        "augment_minority": {"augmentation": {"enabled": True, "minority_only": True}},
    },
    # Гиперпараметры бустинга
    "model": {
        "gb_shallow":  {"model": SHALLOW},
        "gb_default":  {"model": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1}},
        "gb_deep":     {"model": {"n_estimators": 200, "max_depth": 7, "learning_rate": 0.05}},
        "gb_slow":     {"model": {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.02}},
    },
    # Лучшая модель (gb_shallow) в сочетании с вариантами балансировки:
    # группы выше меняли по одному фактору, здесь проверяем их сочетание
    "final": {
        f"shallow_{name}": {"model": SHALLOW, **changes}
        for name, changes in {
            "baseline":          {"augmentation": {"enabled": False}, "sampling": {"method": "none"}},
            "smote_only":        {"augmentation": {"enabled": False}, "sampling": {"method": "smote"}},
            "augment_minority":  {"augmentation": {"enabled": True, "minority_only": True},
                                  "sampling": {"method": "none"}},
            "augment_minority_smote": {"augmentation": {"enabled": True, "minority_only": True},
                                       "sampling": {"method": "smote"}},
            "augment_and_smote": {"augmentation": {"enabled": True}, "sampling": {"method": "smote"}},
        }.items()
    },
}


def deep_update(base, changes):
    out = copy.deepcopy(base)
    for k, v in changes.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def main():
    groups = sys.argv[1:] or list(EXPERIMENTS)
    unknown = [g for g in groups if g not in EXPERIMENTS]
    if unknown:
        sys.exit(f"Неизвестные группы: {unknown}. Есть: {list(EXPERIMENTS)}")

    base = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    X, y = load_train(base)
    tracking.setup()
    lineage = tracking.lineage_tags()

    results = []
    for group in groups:
        for name, changes in EXPERIMENTS[group].items():
            params = deep_update(base, changes)
            t0 = time.time()
            with mlflow.start_run(run_name=f"{group}/{name}"):
                mlflow.set_tags({**lineage, "stage": "experiment", "group": group})
                mlflow.log_params(tracking.flatten(params))
                metrics = cross_validate(params, X, y)
                metrics["fit_seconds"] = time.time() - t0
                mlflow.log_metrics(metrics)
            results.append((group, name, metrics))
            print(f"{group:>15}/{name:<18} AUC {metrics['cv_roc_auc_mean']:.4f}"
                  f" ± {metrics['cv_roc_auc_std']:.4f}  PR-AUC {metrics['cv_pr_auc']:.4f}"
                  f"  F1 {metrics['cv_f1_at_threshold']:.4f}  ({metrics['fit_seconds']:.0f} c)")

    best = max(results, key=lambda r: r[2]["cv_f1_at_threshold"])
    print(f"\nЛучший по CV F1: {best[0]}/{best[1]} "
          f"(F1 {best[2]['cv_f1_at_threshold']:.4f}, AUC {best[2]['cv_roc_auc_mean']:.4f})")


if __name__ == "__main__":
    main()
