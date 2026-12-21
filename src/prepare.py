"""Стадия prepare: чистка и разбиение на train / production / test.

Здесь нет ничего, что учится на данных: только удаление идентификаторов и
дубликатов и стратифицированное разбиение. Всё остальное (выбросы,
масштабирование, аугментация, SMOTE) делается в пайплайне модели только на
train. Это и устраняет утечку из ДЗ 1.1, где SMOTE шёл до разбиения.

Выборки:
    test       (20%) - финальная оценка и сравнение версий модели; не меняется
                       между переобучениями, поэтому версии сравнимы
    production (10% от остатка) - "будущие клиенты": модель их не видит, из них
                       генератор нагрузки берёт запросы к сервису, и только их
                       метки возвращаются как обратная связь
    train      (остальное) + размеченные данные из продакшена (feedback.csv)
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.features import FEATURES


def main():
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    p_data, p_split = params["data"], params["split"]
    target = p_data["target"]

    df = pd.read_csv(p_data["raw_path"])
    n_raw = len(df)
    df = df.drop(columns=p_data["drop_cols"]).drop_duplicates()
    df = df[FEATURES + [target]]

    rest, test = train_test_split(df, test_size=p_split["test_size"],
                                  random_state=p_split["random_state"], stratify=df[target])
    train, production = train_test_split(rest, test_size=p_split["production_share"],
                                         random_state=p_split["random_state"],
                                         stratify=rest[target])

    # Обратная связь: клиенты из продакшена, для которых стал известен исход
    feedback = pd.read_csv(p_data["feedback_path"])
    feedback = feedback[FEATURES + [target]] if len(feedback) else feedback
    if len(feedback):
        train = pd.concat([train, feedback], ignore_index=True)

    out = Path(p_data["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    production.to_csv(out / "production.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    print(f"Исходных строк: {n_raw}, после чистки: {len(df)}")
    print(f"train:      {len(train)} (отток {train[target].mean():.2%}), "
          f"из них обратная связь: {len(feedback)}")
    print(f"production: {len(production)} (отток {production[target].mean():.2%})")
    print(f"test:       {len(test)} (отток {test[target].mean():.2%})")


if __name__ == "__main__":
    main()
