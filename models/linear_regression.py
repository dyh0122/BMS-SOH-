"""线性回归模型配置。"""

from sklearn.linear_model import LinearRegression


def create_model() -> LinearRegression:
    return LinearRegression()

