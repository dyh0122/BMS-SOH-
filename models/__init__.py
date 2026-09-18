"""集中创建项目使用的全部模型。"""

from models.decision_tree import create_model as create_decision_tree
from models.linear_regression import create_model as create_linear_regression
from models.random_forest import create_model as create_random_forest
from models.xgboost_model import create_model as create_xgboost


def create_models() -> dict[str, object]:
    """返回名称与模型对象的映射，供训练流程统一调用。"""
    return {
        "LinearRegression": create_linear_regression(),
        "DecisionTree": create_decision_tree(),
        "RandomForest": create_random_forest(),
        "XGBoost": create_xgboost(),
    }

