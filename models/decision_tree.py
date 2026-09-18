"""决策树回归模型配置。"""

from sklearn.tree import DecisionTreeRegressor


def create_model() -> DecisionTreeRegressor:
    return DecisionTreeRegressor(max_depth=3, random_state=42)

