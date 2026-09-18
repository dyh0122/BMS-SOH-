"""BMS SOH 预测项目入口。

本文件只负责组织流程，具体的数据校验、预处理、训练、评价和绘图分别由 src/
中的模块实现。训练入口只读取 CSV，不负责下载或解析原始 MATLAB 数据。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import DATA_FILE, FEATURE_COLUMNS, OUTPUT_ROOT, TARGET_COLUMN, TEST_BATTERY
from models import create_models
from src.data_loader import load_battery_csv
from src.data_split import split_by_battery
from src.evaluator import evaluate_models, save_result_csv
from src.preprocessing import prepare_data
from src.trainer import save_models, train_models
from src.visualizer import plot_model_comparison, plot_soh_predictions


def parse_args() -> argparse.Namespace:
    """解析运行参数；不传参数时使用 config.py 中的默认值。"""
    parser = argparse.ArgumentParser(description="从 CSV 训练和测试 BMS SOH 回归模型")
    parser.add_argument("--data-file", type=Path, default=DATA_FILE, help="输入 CSV 路径")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT, help="结果根目录")
    parser.add_argument("--test-battery", default=TEST_BATTERY, help="整块测试电池编号")
    return parser.parse_args()


def main() -> None:
    """执行 CSV 读取、按电池划分、训练评估和结果输出。"""
    args = parse_args()

    # 1. 读取 CSV 并检查字段、数据类型、重复周期和目标值范围。
    data = load_battery_csv(args.data_file, FEATURE_COLUMNS, TARGET_COLUMN)

    # 2. 将指定电池完整留作测试，其他电池作为训练集。
    train_data, test_data = split_by_battery(data, args.test_battery)

    # 3. 提取模型特征和 SOH 标签，并用训练集中位数填补缺失值。
    prepared = prepare_data(train_data, test_data, FEATURE_COLUMNS, TARGET_COLUMN)

    print(f"数据文件：{args.data_file.resolve()}")
    print(f"训练电池：{sorted(train_data['battery_id'].unique())}")
    print(f"测试电池：{args.test_battery}")
    print(f"训练样本数：{len(train_data)}，测试样本数：{len(test_data)}\n")

    # 4. 创建并训练线性回归、决策树、随机森林和 XGBoost。
    trained_models = train_models(create_models(), prepared.x_train, prepared.y_train)

    # 5. 生成汇总指标表和逐周期预测表。
    metrics, predictions = evaluate_models(
        trained_models,
        prepared.x_test,
        prepared.y_test,
        test_data,
    )
    print("\n模型评价结果：")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    # 6. 分类保存模型文件、CSV 表格和 matplotlib PNG 图像。
    model_dir = args.output_dir / "models"
    csv_dir = args.output_dir / "csv"
    figure_dir = args.output_dir / "figures"

    save_models(trained_models, FEATURE_COLUMNS, prepared.medians, model_dir)
    save_result_csv(metrics, predictions, csv_dir)
    plot_soh_predictions(predictions, figure_dir / "soh_predictions.png")
    plot_model_comparison(metrics, figure_dir / "model_comparison.png")

    print(f"\n模型文件：{model_dir.resolve()}")
    print(f"CSV 结果：{csv_dir.resolve()}")
    print(f"PNG 图像：{figure_dir.resolve()}")


if __name__ == "__main__":
    main()

