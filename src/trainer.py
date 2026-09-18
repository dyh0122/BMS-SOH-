"""模型训练和持久化。"""

from pathlib import Path

import joblib
import pandas as pd


def train_models(
    models: dict[str, object],
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, object]:
    """利用统一的 fit 接口依次训练全部回归模型。"""
    for name, model in models.items():
        print(f"正在训练：{name}")
        model.fit(x_train, y_train)
    return models


def save_models(
    models: dict[str, object],
    feature_columns: list[str],
    medians: pd.Series,
    output_dir: Path,
) -> None:
    """保存模型及其特征顺序、缺失值填补参数。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model_bundle = {
            "model": model,
            "feature_columns": feature_columns,
            "medians": medians,
        }
        joblib.dump(model_bundle, output_dir / f"{name}.joblib")

