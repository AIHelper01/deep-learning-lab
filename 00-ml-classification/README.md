# 机器学习 · 分类问题

中文课程 · **本课的中文课件是母本** · [English mirror](../english/00-ml-classification/README.md) · [中文总览](../README.zh-CN.md)

经典机器学习入门课。一本 Notebook 走完一个完整项目，与其余课程共用仓库根 `uv sync` 出来的同一个内核：
数据准备、EDA、预处理、特征工程，六种经典分类器 + XGBoost/LightGBM 对比、GridSearchCV 超参寻优、
pickle/joblib/ONNX 模型保存，直到可复用的 Pipeline 工作流。

**应用场景：根据表格预测一个类别。** 用乘客信息判定生还与否，示范分类项目怎么做；评估时必须有真实标签，不把模型用于现实安全决策。

第一次做实验？先看[怎么跑一条样本和读图](../docs/first-lesson.zh-CN.md)。

## 从训练到预测

第一次按第 1–6 章完成 SVM 主线：3.8 用默认参数预测，4.5 用调优后的模型预测，4.6 对照样本与留出集整体表现。之后把完整流程包成 Pipeline，用 joblib 保存和重载一次。第 7 章的其他分类器、进阶 Pipeline、pickle、ONNX 和提升树可选读。

1. 核对生存标签和缺失值。分出留出集，记录进入模型的列、顺序和编码。
2. 用训练集拟合分类器，比较交叉验证得分。每折都应在该折的训练部分拟合预处理，后面的 Pipeline 示例展示了这个做法。
3. 用验证结果选择参数，检查留出集的混淆矩阵。行表示真实类别，列表示预测类别。
4. 保存并重载 Pipeline，输入无标签数据。按 PassengerId 核对输出行数和顺序。Survived 的 0 表示未生还，1 表示生还。比较导出的 ONNX 与原模型的预测结果。

## 第一次做分类，先问三个问题

1. **数据里什么是答案？** `Survived` 是真实标签，不放进特征矩阵。年龄、舱等和登船港口才是模型可用的信息；乘客编号只用来把输出和原人对上。
2. **分数从哪里来？** 训练集用于学习，交叉验证用于挑参数，留出集用于验收。优先把这三种用途分清楚，再比较模型分数。留出集有真实答案；提交文件对应的未标注数据没有答案，不能用它直接计算准确率。
3. **看到一条改对，能换模型了吗？** 先看 4.6 的单条预测，再看全体样本中改对和改错各有多少。把一个好案例当解释，不要当整体性能证明。

## 从 Notebook 开始

[01 泰坦尼克号生存预测](notebooks/01_Titanic-Case.ipynb)是二分类案例，预测乘客生存与否。Notebook 保留了真实运行的「预期输出」，包括指标和 `assets/` 中的配图。

- [数据准备](data/README.md) · [运行产物](outputs/README.md) · [参考图片](assets/README.md)

## 运行

从仓库根目录执行，或用 PowerShell 启动器打开 Notebook。

```bash
uv run python english/scripts/execute_and_save.py --group ml --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

```powershell
./start-notebooks.ps1 -Language zh-CN -Module ml
```

## 改课件

**只改这一侧**，然后按序刷新英文镜像（否则 `check_parity.py` 会报单元数不对齐）：

```bash
uv run python scripts/build_english_course.py --force   # 中文 -> 英文派生
uv run python english/scripts/execute_and_save.py --group ml --language en
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

新增中文单元或中文注释行时，`scripts/titanic_en.py` 的译文表必须同步补上，否则派生直接报错，
不会留下过期英文。两侧各自的「预期输出」由执行 + 内嵌脚本按语言重新生成。
