"""模型输入特征预处理。"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class PreparedData:
    """训练和测试所需的数据，以及未来推理需要复用的预处理参数。"""

    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    medians: pd.Series


def prepare_data(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
) -> PreparedData:
    """提取特征和标签，并用训练集的中位数填补缺失特征。"""
    x_train = train_data[feature_columns].copy()
    x_test = test_data[feature_columns].copy()

    # 只能从训练集计算中位数，不能提前读取测试电池的统计信息。
    medians = x_train.median()
    all_missing_columns = medians[medians.isna()].index.tolist()
    if all_missing_columns:
        raise ValueError(f"以下训练特征整列为空，无法填补：{all_missing_columns}")

    x_train = x_train.fillna(medians)
    x_test = x_test.fillna(medians)
    if x_test.isna().any().any():
        raise ValueError("测试特征填补后仍存在空值")

    return PreparedData(
        x_train=x_train,
        y_train=train_data[target_column].copy(),
        x_test=x_test,
        y_test=test_data[target_column].copy(),
        medians=medians,
    )

