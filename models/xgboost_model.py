"""XGBoost 回归模型配置。"""

from xgboost import XGBRegressor


def create_model() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

