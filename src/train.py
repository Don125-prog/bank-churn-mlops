"""Стадия train: обучение пайплайна, кросс-валидация, подбор порога.

Пайплайн: признаки -> обрезка выбросов и масштабирование -> аугментация
шумом -> SMOTE -> Gradient Boosting. Аугментация и SMOTE находятся внутри
imblearn.Pipeline, поэтому применяются только при fit, то есть только к
обучающим фолдам. Валидационные фолды и тест остаются с реальным
соотношением классов (~20% оттока).

Каждый запуск записывается в MLflow: параметры, CV-метрики, модель с
сигнатурой входа и теги версии кода и данных. Модель регистрируется в
Model Registry под именем bank-churn.
"""
import json
import os
import warnings
from pathlib import Path

# joblib на Windows ищет число физических ядер через утилиту wmic, которой нет
# в новых сборках Windows 11, и печатает пугающий трейсбек. Поиск пропускается,
# только если лимит строго меньше числа ядер, поэтому оставляем одно ядро системе.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import tracking
from src.features import FEATURES, build_preprocessing_steps, gaussian_noise_augment


def build_pipeline(params):
    p_aug, p_smp, p_out = params["augmentation"], params["sampling"], params["outliers"]
    steps = build_preprocessing_steps(p_out["lower_q"], p_out["upper_q"])
    if p_aug["enabled"]:
        steps.append(("augment", FunctionSampler(
            func=gaussian_noise_augment,
            validate=False,
            kw_args={
                "noise_level": p_aug["noise_level"],
                "n_copies": p_aug["n_copies"],
                "minority_only": p_aug["minority_only"],
                "random_state": params["model"]["random_state"],
            },
        )))
    if p_smp["method"] == "smote":
        steps.append(("smote", SMOTE(k_neighbors=p_smp["k_neighbors"],
                                     random_state=params["model"]["random_state"])))
    steps.append(("model", GradientBoostingClassifier(**params["model"])))
    return Pipeline(steps)


def best_f1_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))  # последняя точка кривой не имеет порога
    return float(thresholds[i]), float(f1[i])


def cross_validate(params, X, y):
    """CV на train. Out-of-fold вероятности: каждый объект предсказан моделью,
    которая его не видела. По ним считаем метрики и подбираем порог."""
    pipeline = build_pipeline(params)
    cv = StratifiedKFold(n_splits=params["cv"]["n_splits"], shuffle=True,
                         random_state=params["split"]["random_state"])
    oof = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    fold_auc = [roc_auc_score(y.iloc[v], oof[v]) for _, v in cv.split(X, y)]
    threshold, cv_f1 = best_f1_threshold(y, oof)
    return {
        "cv_roc_auc_mean": float(np.mean(fold_auc)),
        "cv_roc_auc_std": float(np.std(fold_auc)),
        "cv_pr_auc": float(average_precision_score(y, oof)),
        "cv_f1_at_0.5": float(f1_score(y, oof >= 0.5)),
        "cv_f1_at_threshold": cv_f1,
        "threshold": threshold,
    }


def load_train(params):
    train = pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv")
    return train[FEATURES], train[params["data"]["target"]]


def main():
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    X, y = load_train(params)

    tracking.setup()
    with mlflow.start_run(run_name="dvc-train") as run:
        mlflow.set_tags({**tracking.lineage_tags(), "stage": "dvc"})
        mlflow.log_params(tracking.flatten(params))

        cv_metrics = cross_validate(params, X, y)
        mlflow.log_metrics(cv_metrics)

        # Финальная модель на всём train
        pipeline = build_pipeline(params).fit(X, y)

        Path("models").mkdir(exist_ok=True)
        joblib.dump(pipeline, "models/model.pkl")
        meta = {"threshold": cv_metrics["threshold"], "features": FEATURES,
                "mlflow_run_id": run.info.run_id}

        # Модель в MLflow: сигнатура фиксирует имена и типы входных полей,
        # code_paths кладёт рядом src/, где описаны собственные трансформеры.
        example = X.head(5)
        # Целые поля в сигнатуре оставляем целыми: пропуски модель не поддерживает,
        # и сервис должен отклонять такой запрос, а не подставлять float.
        warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")
        signature = infer_signature(example, pipeline.predict_proba(example)[:, 1])
        info = mlflow.sklearn.log_model(
            pipeline, artifact_path="model", signature=signature,
            input_example=example, code_paths=["src"],
            registered_model_name=tracking.MODEL_NAME,
        )
        meta["model_version"] = int(info.registered_model_version)
        json.dump(meta, open("models/model_meta.json", "w", encoding="utf-8"), indent=2)

    Path("reports").mkdir(exist_ok=True)
    json.dump(cv_metrics, open("reports/cv_metrics.json", "w", encoding="utf-8"), indent=2)
    for k, v in cv_metrics.items():
        print(f"{k:>22}: {v:.4f}")
    print(f"MLflow run {meta['mlflow_run_id']}, модель {tracking.MODEL_NAME} v{meta['model_version']}")


if __name__ == "__main__":
    main()
