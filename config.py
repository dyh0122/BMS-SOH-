"""项目的集中配置。

路径和特征名称统一放在这里，避免散落在各个模块中。以后更换 CSV、测试电池
或模型输入特征时，优先修改本文件。
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "battery_cycles.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

MODEL_OUTPUT_DIR = OUTPUT_ROOT / "models"
CSV_OUTPUT_DIR = OUTPUT_ROOT / "csv"
FIGURE_OUTPUT_DIR = OUTPUT_ROOT / "figures"

TEST_BATTERY = "B0018"
TARGET_COLUMN = "soh"

# capacity_ah 用于核对真实容量，但不能作为输入特征，否则会造成标签泄漏。
FEATURE_COLUMNS = [
    "cycle_index",
    "ambient_temperature",
    "voltage_mean",
    "voltage_min",
    "voltage_std",
    "current_abs_mean",
    "temperature_mean",
    "temperature_max",
]

