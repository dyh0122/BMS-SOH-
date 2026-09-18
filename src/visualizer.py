"""使用 matplotlib 生成静态 PNG 图表。"""

from pathlib import Path

import matplotlib

# 使用非交互后端，确保在没有图形界面的服务器上也能正常保存 PNG。
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_soh_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
    """绘制真实 SOH 与各模型逐周期预测曲线。"""
    metadata_columns = {"battery_id", "cycle_index", "capacity_ah", "actual_soh"}
    model_names = [column for column in predictions.columns if column not in metadata_columns]
    battery_id = predictions["battery_id"].iloc[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 6))
    plt.plot(
        predictions["cycle_index"],
        predictions["actual_soh"],
        color="black",
        linewidth=2.2,
        label="Actual SOH",
    )
    for model_name in model_names:
        plt.plot(
            predictions["cycle_index"],
            predictions[model_name],
            linewidth=1.5,
            alpha=0.85,
            label=model_name,
        )

    plt.axhline(0.7, color="red", linestyle="--", label="EOL (SOH=0.7)")
    plt.xlabel("Discharge cycle")
    plt.ylabel("SOH")
    plt.title(f"NASA battery SOH prediction - {battery_id}")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_model_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    """使用分组柱状图比较各模型的 MAE 和 RMSE。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chart_data = metrics.set_index("model")[["MAE", "RMSE"]]
    axis = chart_data.plot(kind="bar", figsize=(9, 5), color=["#4C78A8", "#F58518"])
    axis.set_title("Model error comparison")
    axis.set_xlabel("Model")
    axis.set_ylabel("Error")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

