"""回归模型评价与结果表生成。"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def evaluate_models(
    models: dict[str, object],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算每个模型的 MAE、RMSE、R²，并生成逐周期预测表。"""
    predictions = test_data[["battery_id", "cycle_index", "capacity_ah"]].copy()
    predictions["actual_soh"] = y_test.to_numpy()
    metric_rows: list[dict[str, float | str]] = []

    for name, model in models.items():
        predicted = model.predict(x_test)
        predictions[name] = predicted
        metric_rows.append(
            {
                "model": name,
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": root_mean_squared_error(y_test, predicted),
                "R2": r2_score(y_test, predicted),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    return metrics, predictions.reset_index(drop=True)


def save_result_csv(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
) -> None:
    """以 UTF-8-SIG 保存 CSV，方便使用中文版 Excel 直接打开。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
