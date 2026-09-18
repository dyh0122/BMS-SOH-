"""将现有 NASA MATLAB 电池文件一次性转换为训练所需 CSV。

该脚本属于数据准备工具，不会被 main.py 调用。真实项目如果已经从 BMS 或台架
导出了相同字段结构的 CSV，可以完全不运行本脚本。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_FILE  # noqa: E402


BATTERY_IDS = ("B0005", "B0006", "B0007", "B0018")
NOMINAL_CAPACITY_AH = 2.0


def _number(value: object, default: float = np.nan) -> float:
    """把 MATLAB 标量或单元素数组安全转换为浮点数。"""
    try:
        values = np.asarray(value, dtype=float).reshape(-1)
        return float(values[0]) if values.size else default
    except (TypeError, ValueError):
        return default


def _finite_array(value: object) -> np.ndarray:
    """把 MATLAB 向量转为一维数组并删除 NaN/无穷值。"""
    try:
        values = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=float)
    return values[np.isfinite(values)]


def convert_battery(mat_path: Path, battery_id: str) -> pd.DataFrame:
    """将一块电池的每个有效放电周期转换为一行统计特征。"""
    content = loadmat(mat_path, simplify_cells=True)
    cycles = content[battery_id]["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]

    rows: list[dict[str, float | str]] = []
    discharge_index = 0
    for cycle in np.asarray(cycles, dtype=object).reshape(-1):
        if not isinstance(cycle, dict) or str(cycle.get("type", "")) != "discharge":
            continue

        cycle_data = cycle.get("data", {})
        if not isinstance(cycle_data, dict):
            continue

        capacity = _number(cycle_data.get("Capacity"))
        voltage = _finite_array(cycle_data.get("Voltage_measured"))
        current = _finite_array(cycle_data.get("Current_measured"))
        temperature = _finite_array(cycle_data.get("Temperature_measured"))
        if not np.isfinite(capacity) or not voltage.size or not temperature.size:
            continue

        discharge_index += 1
        rows.append(
            {
                "battery_id": battery_id,
                "cycle_index": discharge_index,
                "ambient_temperature": _number(cycle.get("ambient_temperature")),
                "voltage_mean": float(voltage.mean()),
                "voltage_min": float(voltage.min()),
                "voltage_std": float(voltage.std()),
                "current_abs_mean": float(np.abs(current).mean()) if current.size else np.nan,
                "temperature_mean": float(temperature.mean()),
                "temperature_max": float(temperature.max()),
                "capacity_ah": capacity,
                "soh": capacity / NOMINAL_CAPACITY_AH,
            }
        )

    if not rows:
        raise ValueError(f"{mat_path} 中没有找到有效放电周期")
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将 NASA MAT 文件转换为周期级 CSV")
    parser.add_argument("--mat-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-file", type=Path, default=DATA_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = []
    for battery_id in BATTERY_IDS:
        mat_path = args.mat_dir / f"{battery_id}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"找不到 NASA 文件：{mat_path}")
        battery_data = convert_battery(mat_path, battery_id)
        frames.append(battery_data)
        print(f"{battery_id}：转换 {len(battery_data)} 个放电周期")

    result = pd.concat(frames, ignore_index=True)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_file, index=False, encoding="utf-8-sig")
    print(f"CSV 已保存：{args.output_file.resolve()}，共 {len(result)} 行")


if __name__ == "__main__":
    main()

