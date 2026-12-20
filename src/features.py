"""Преобразования признаков, которые входят в сохраняемую модель.

Всё, что учится на данных (границы выбросов, масштаб, шум), живёт внутри
пайплайна и обучается только на train. Поэтому сервис получает сырые поля
клиента и прогоняет их через ровно те же шаги, что и при обучении.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Сырые поля, которые приходят на вход модели (и в API сервиса)
BINARY_RAW = ["Has Credit Card", "Is Active Member"]
CATEGORICAL_RAW = ["Geography", "Gender"]
FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "Num Of Products", "Has Credit Card", "Is Active Member", "Estimated Salary"]

# Производные признаки (из ДЗ 1.1)
ENGINEERED = ["BalanceSalaryRatio", "AgeGroup", "CreditScoreGroup"]

# Непрерывные признаки: их обрезаем по перцентилям, масштабируем и зашумляем
CONTINUOUS = ["CreditScore", "Age", "Balance", "Estimated Salary", "BalanceSalaryRatio"]
# Дискретные числовые: масштабируем, но не зашумляем
DISCRETE = ["Tenure", "Num Of Products", "AgeGroup", "CreditScoreGroup"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Построчные признаки из ДЗ 1.1. Ничего не учит, утечки нет."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["BalanceSalaryRatio"] = X["Balance"] / (X["Estimated Salary"] + 1)
        X["AgeGroup"] = pd.cut(X["Age"], bins=[-np.inf, 30, 40, 50, 60, np.inf],
                               labels=False, include_lowest=True)
        X["CreditScoreGroup"] = pd.cut(X["CreditScore"], bins=[-np.inf, 580, 670, 740, 800, np.inf],
                                       labels=False, include_lowest=True)
        return X


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Обрезает значения по перцентилям, посчитанным на train.

    В ДЗ 1.1 выбросы удалялись по всему датасету, включая тест. В сервисе
    строку удалить нельзя, поэтому значения обрезаются до границ из train.
    """

    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def build_preprocessing_steps(lower_q, upper_q):
    """Шаги препроцессинга для imblearn.Pipeline.

    Возвращается список шагов, а не Pipeline: imblearn не допускает вложенный
    Pipeline как шаг. Порядок выходных колонок: CONTINUOUS, DISCRETE,
    бинарные, one-hot. Непрерывные идут первыми, чтобы аугментация знала,
    какие столбцы зашумлять.
    """
    continuous = Pipeline([
        ("clip", QuantileClipper(lower_q, upper_q)),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("continuous", continuous, CONTINUOUS),
        ("discrete", StandardScaler(), DISCRETE),
        ("binary", "passthrough", BINARY_RAW),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_RAW),
    ], verbose_feature_names_out=False)
    return [("engineer", FeatureEngineer()), ("columns", columns)]


def gaussian_noise_augment(X, y, noise_level=0.03, n_copies=1, minority_only=False,
                           n_continuous=len(CONTINUOUS), random_state=42):
    """Аугментация: добавляет зашумлённые копии обучающих объектов.

    Шум добавляется только к непрерывным признакам (они уже стандартизованы,
    поэтому noise_level задаётся в единицах std). Дискретные, бинарные и
    one-hot признаки копируются без изменений. Вызывается из imblearn
    FunctionSampler, то есть только при fit: на тесте и в сервисе не работает.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if n_copies <= 0 or noise_level <= 0:
        return X, y
    rng = np.random.default_rng(random_state)
    base = (y == 1) if minority_only else np.ones(len(y), dtype=bool)
    X_src, y_src = X[base], y[base]
    X_parts, y_parts = [X], [y]
    for _ in range(n_copies):
        X_new = X_src.copy()
        X_new[:, :n_continuous] += rng.normal(0.0, noise_level, size=(len(X_new), n_continuous))
        X_parts.append(X_new)
        y_parts.append(y_src)
    return np.vstack(X_parts), np.concatenate(y_parts)
