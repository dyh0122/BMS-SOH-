"""CSV 数据读取与基础质量检查。"""

from pathlib import Path

import pandas as pd


def load_battery_csv(
    csv_path: Path,
    feature_columns: list[str],
    target_column: str,
) -> pd.DataFrame:
    """读取电池周期 CSV，并检查训练所需的字段和数据类型。"""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{csv_path}\n"
            "如果使用 NASA MAT 数据，请先运行 scripts/convert_nasa_mat_to_csv.py。"
        )

    data = pd.read_csv(csv_path)
    required_columns = {
        "battery_id",
        "cycle_index",
        "capacity_ah",
        target_column,
        *feature_columns,
    }
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(f"CSV 缺少必要字段：{missing_columns}")
    if data.empty:
        raise ValueError("CSV 中没有任何数据")

    data = data.copy()
    data["battery_id"] = data["battery_id"].astype("string").str.strip()
    if data["battery_id"].isna().any() or (data["battery_id"] == "").any():
        raise ValueError("battery_id 中存在空值")

    numeric_columns = list(dict.fromkeys([*feature_columns, "capacity_ah", target_column]))
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # 特征允许缺失，后续仅使用训练集的中位数填补；标签和关键标识不允许缺失。
    critical_columns = ["cycle_index", "capacity_ah", target_column]
    if data[critical_columns].isna().any().any():
        invalid_counts = data[critical_columns].isna().sum()
        invalid_counts = invalid_counts[invalid_counts > 0].to_dict()
        raise ValueError(f"关键数值字段包含空值或非法文本：{invalid_counts}")

    if not data[target_column].between(0.0, 1.5).all():
        raise ValueError(f"{target_column} 应处于合理范围 0～1.5")

    duplicate_mask = data.duplicated(["battery_id", "cycle_index"], keep=False)
    if duplicate_mask.any():
        examples = data.loc[duplicate_mask, ["battery_id", "cycle_index"]].head()
        raise ValueError(f"存在重复的电池周期：\n{examples.to_string(index=False)}")

    return data.sort_values(["battery_id", "cycle_index"]).reset_index(drop=True)

