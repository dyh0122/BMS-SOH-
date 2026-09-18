# BMS 电池 SOH 预测工程

本项目从周期级 CSV 读取电池数据，使用线性回归、决策树、随机森林和 XGBoost
预测 SOH，并输出模型文件、评价 CSV 和 matplotlib PNG 图像。

## 工程结构

```text
BMS_ML_Project/
├── main.py                 # 唯一入口：组织训练流程
├── config.py               # 路径、特征和默认测试电池
├── models/                 # 模型定义包
│   ├── __init__.py         #   create_models() 统一入口
│   ├── linear_regression.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   └── xgboost_model.py
├── src/                    # 核心流程模块
│   ├── data_loader.py      #   CSV 读取与质量检查
│   ├── data_split.py       #   按电池划分训练/测试集
│   ├── preprocessing.py    #   特征提取与缺失值填补
│   ├── trainer.py          #   模型训练与持久化
│   ├── evaluator.py        #   评价指标与结果表
│   └── visualizer.py       #   matplotlib PNG 图表
├── scripts/                # 辅助工具
│   └── convert_nasa_mat_to_csv.py
├── data/raw/               # 输入 CSV
└── outputs/
    ├── models/             # joblib 模型文件
    ├── csv/                # metrics.csv、predictions.csv
    └── figures/            # matplotlib PNG
```

## CSV 字段

一行代表一个有效放电周期。默认需要以下字段：

```text
battery_id, cycle_index, ambient_temperature,
voltage_mean, voltage_min, voltage_std, current_abs_mean,
temperature_mean, temperature_max, capacity_ah, soh
```

`capacity_ah` 仅用于结果核对，不能作为模型输入，因为 `soh = capacity_ah / 2.0`。

## 运行

如果已经有项目格式的 CSV，直接执行：

```powershell
.\.venv\Scripts\python.exe main.py
```

从项目中现有的 NASA `.mat` 文件重新生成 CSV：

```powershell
.\.venv\Scripts\python.exe scripts\convert_nasa_mat_to_csv.py
```

指定其他 CSV、测试电池或输出目录：

```powershell
.\.venv\Scripts\python.exe main.py --data-file data\raw\battery_cycles.csv --test-battery B0007 --output-dir outputs
```

默认用 B0005、B0006、B0007 训练，使用完整 B0018 测试，防止同一电池的相邻
周期同时出现在训练集和测试集中。

## 扩展模型

在 `models/` 下新建文件（如 `lightgbm_model.py`），定义 `create_model()` 函数，
然后在 `models/__init__.py` 的 `create_models()` 中注册即可，无需修改其他文件。

