"""训练集和测试集划分。"""

import pandas as pd


def split_by_battery(
    data: pd.DataFrame,
    test_battery: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """使用完整电池划分数据，防止相邻周期跨集合造成数据泄漏。"""
    available = sorted(data["battery_id"].unique())
    if test_battery not in available:
        raise ValueError(f"测试电池 {test_battery} 不在 CSV 中，可选值：{available}")

    train_data = data[data["battery_id"] != test_battery].copy()
    test_data = data[data["battery_id"] == test_battery].copy()
    if train_data.empty:
        raise ValueError("训练集为空：CSV 至少需要包含两块不同的电池")

    return train_data, test_data.sort_values("cycle_index")

