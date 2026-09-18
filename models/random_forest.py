"""随机森林回归模型配置。"""

from sklearn.ensemble import RandomForestRegressor


def create_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )

