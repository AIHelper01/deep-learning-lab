# 00 机器学习 · 回归

和 [00 分类课](../00-ml-classification/README.md) 并行。分类预测一个类别，回归预测一个连续数值。这里从「根据车重预测 MPG（Miles Per Gallon，英里/加仑）」入手，再加马力、年份等特征，并用同一留出集读懂 MAE、RMSE 和 R²。

[打开 Auto MPG Notebook](notebooks/01_Auto-MPG-Regression.ipynb) · [英文版](../english/00-ml-regression/README.md) · [数据来源与许可](data/README.md)

**应用场景：根据表格预测一个数值。** 这次用历史车型参数估算 MPG。验收问的是「平均预测差了几个 MPG」，不是「猜对了多少辆车」。

第一次做实验？先看[怎么跑一条样本和读图](../docs/first-lesson.zh-CN.md)。

## 从训练到预测

先用车重拟合一条直线，对照课件的 4,000 磅例子。正式项目改用综合特征的 RBF-SVR：先看默认模型，再用分组交叉验证搜索 C、epsilon 和 gamma，最后比较留出集误差及 5 条无标签预测。最后看残差图，再保存并重载完整 Pipeline。


先用 `LabeledData.csv` 的 393 条带标签记录划分训练与留出数据，模型选择不看留出集。最后用 `UnlabeledData.csv` 的 5 条记录生成提交预测，不参与评分。Notebook 的主线与同编号分类课一致：数据、特征、基线模型、调优和预测、Pipeline、保存。

## 从 Notebook 开始

第一次按顺序运行到「保存和重载」，拓展练习可以之后再做。

拓展章保留主线 RBF-SVR，并用五折分组交叉验证对比多元线性回归、Ridge、Lasso、KNN、SVR、决策树、随机森林和 GBDT。比较只用训练集，不改提交模型。

## 运行

项目共用仓库根 uv 环境。数据已随课件提供，运行 Notebook 不用连接 Kaggle。

```bash
uv sync --locked
uv run python english/scripts/execute_and_save.py --group regression --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 00-ml-regression
```

PowerShell 可用 `./start-notebooks.ps1 -Language zh-CN -Module regression`。原有 `-Module ml` 仍打开分类课。输出放在本模块的 `outputs/auto-mpg/`。
