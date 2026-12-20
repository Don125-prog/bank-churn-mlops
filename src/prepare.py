"""Стадия prepare: чистка и разбиение на train/test.

Здесь нет ничего, что учится на данных: только удаление идентификаторов и
дубликатов и стратифицированное разбиение. Всё остальное (выбросы,
масштабирование, аугментация, SMOTE) делается в пайплайне модели только на
train. Это и устраняет утечку из ДЗ 1.1, где SMOTE шёл до разбиения.
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.features import FEATURES


def main():
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    p_data, p_split = params["data"], params["split"]

    df = pd.read_csv(p_data["raw_path"])
    n_raw = len(df)
    df = df.drop(columns=p_data["drop_cols"]).drop_duplicates()
    df = df[FEATURES + [p_data["target"]]]

    train, test = train_test_split(
        df,
        test_size=p_split["test_size"],
        random_state=p_split["random_state"],
        stratify=df[p_data["target"]],
    )

    out = Path(p_data["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    target = p_data["target"]
    print(f"Исходных строк: {n_raw}, после чистки: {len(df)}")
    print(f"train: {len(train)} (отток {train[target].mean():.2%})")
    print(f"test:  {len(test)} (отток {test[target].mean():.2%})")


if __name__ == "__main__":
    main()
