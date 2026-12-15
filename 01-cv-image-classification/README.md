# 图像分类

中文课程（母本） · [English mirror](../english/01-cv-image-classification/README.md) · [中文总览](../README.zh-CN.md)

采用 PyTorch，依次学习数据准备与复现、张量形状、训练与检查点选择、评估与单图预测。
讲解、控制台输出与图表标签均为中文。

**应用场景：给整张图一个类别。** 单个手写数字像一格表单，彩色物体像有待归类的图片。如果还要知道每个物体在图里的位置，任务就变成了目标检测。

第一次做实验？先看[怎么跑一条样本和读图](../docs/first-lesson.zh-CN.md)。

## 四个 Notebook 怎么选

四份正式课件都在 [notebooks/](notebooks/)，按编号学习。每份都保留实跑「预期输出」，清除 Jupyter 原生输出后仍可对照。

| Notebook | 数据与模型 | 和其他课件的区别 |
| --- | --- | --- |
| [01 LeNet 与 MNIST](notebooks/01-lenet-mnist.ipynb) | 灰度手写数字，LeNet 从头训练 | 入门课，走完数据准备、训练、检查点评估和单图预测 |
| [02 LeNet 与 CIFAR-10](notebooks/02-lenet-cifar10.ipynb) | RGB 彩色物体，LeNet 从头训练 | 沿用 LeNet 流程，观察三通道输入和不同类别带来的变化 |
| [03 ResNet18 与 CIFAR-10](notebooks/03-resnet-cifar10.ipynb) | 与 02 同用 CIFAR-10，ResNet18 | 冻结预训练主干，只训练分类头，用同一数据集对照迁移学习与从头训练 |
| [04 LeNet 与自定义图像文件夹](notebooks/04-lenet-custom-data.ipynb) | MNIST 导出为按类别组织的文件夹，LeNet 从头训练 | 重点是用 ImageFolder 加载自定义目录、核对类别索引和生成数据清单 |

## 独立演示：图像分类训练工作台

[05 图像分类训练工作台 · MNIST](notebooks/05-image-classification-studio.ipynb) 可从新内核独立运行。用 LeNet 演示每轮批次进度、深色训练面板和最佳轮次标记。默认先执行完整训练及推理流程。需要从最佳检查点继续训练时，可在启动内核前设置 `COURSE_DASHBOARD_TRAINING=1`，额外权重保存为 `dashboard_best_model.pt`。

## 项目流程与检查点

| 阶段 | 操作与核对 |
| --- | --- |
| 准备与检查数据 | 固定随机种子，查看训练、验证、测试数量和样图。01–03 和 05 使用课堂子集，04 从 MNIST 导出类别文件夹及三份 CSV 索引。 |
| 训练与过程观察 | 先检查输入和 logits 维度，再逐轮记录交叉熵损失和准确率。看训练与验证曲线是否同时改善，以及两者是否开始分开。 |
| 选择、保存与重载 | 按验证准确率保存 `best_model.pt`。测试前重载最佳权重。推理时在所选设备上重建模型，配套保存 `inference_settings.json`。复用权重时保留架构、图像尺寸、归一化和类别顺序。 |
| 留出评估与错误分析 | 第 8 节先统计正确和错误张数，再逐行读混淆矩阵。绿色对角线表示正确，红色表示错判，空白表示零。右侧显示召回率。对照逐类指标、最常见的五种错判和置信度最高的六张错例，用验证集检验改进。 |
| 单图推理 | 默认导出并读取 `sample_input.png`，核对读取后预处理与测试张量一致。修改 `IMAGE_PATH` 可换成自己的文件。左侧显示原图，右侧显示十类概率，图表保存为 `single_prediction.png`。 |
| 批量推理 | 默认实跑六张测试图，按文件名排序、分批推理。修改 `IMAGE_DIR` 可换成自己的目录。结果写入 `batch_predictions.csv`，包含文件名、预测类别和置信度。每页最多六张图，逐张显示真实类别、预测类别和置信度。红框和红字标出错判。可用 `LABELS_BY_FILE` 按文件名提供类别名，缺失标签显示“未知”。图表按页保存为 `batch_predictions_01.png` 等文件。 |

输出位于各语言对应的 `outputs/<实验名>/`。每次重跑会更新同名产物，需要保留不同配置的比较结果时，先复制本轮输出目录。置信度为模型的 softmax 分数，带标签的测试集用于衡量实际准确率。课件的三轮默认实验用于展示工作流。全量数据和外部场景的效果需另行评估。

## 新手怎么读训练曲线和错例

先看一张原图和它的标签，再跑模型。**一个 batch** 是模型一次读入的一小组图片；**一个 epoch** 是大致学完一遍训练集。训练损失下降说明模型越来越能解释训练数据，但如果验证表现停滞或变差，它可能开始记住训练样本。

打开混淆矩阵时**先固定真实类别这一行**。例如真实标签是 7、预测成 1，就去看「真实 7」这一行的「预测 1」那一格，再找实际的错图。置信度高也可能判错，先看笔画或背景，别只看分数。换成没有真实标签的自有图片后，可以展示预测和分数，但不能把分数当作准确率。

## 课堂主线：从旧方案遇到瓶颈，到迭代方案

第一次只跟 01 走完训练、选权重、看错例和单图预测。02 用 LeNet 在更复杂的 CIFAR-10 上建立基线（**37.10%**）；03 保持相同的 CIFAR-10 划分和测试样本，用预训练 ResNet18 的方案达到 **83.60%**。输入尺寸、预处理和训练策略也变化了，不把提升只归因于网络结构。04 专看目录与标签；05 专看训练曲线。

五本都核对重载后的 logits。冒烟结果写入带 `-smoke` 后缀的独立实验目录，不覆盖默认权重。04 还会把 ImageFolder 实际读到的路径与标签逐条对照导出清单，发现多余或缺失文件直接报错。

## 与英文课程的关系

仓库规则是中文课件为母本、`english/` 为派生镜像（见 `../AGENTS.md`），本模块已完全按此方向工作：
`../scripts/build_chinese_course.py` 以中文原文为键（译文表 `../scripts/course_en.py`）
从本模块派生 `../english/01-cv-image-classification/notebooks/` 的英文镜像。两侧的实验配置、随机种子和训练逻辑一致，讲解、控制台文案、图表和类别名按语言呈现。
改课之前先读 `../AGENTS.md` 的 Migration status，不要在错误的方向上重新生成。
中文图表字体由 `../common/course_zh.py` 探测并设置。

## 数据与输出

- `data/MNIST/raw/`：MNIST 原始数据（首次运行也会自动下载）。
- `data/cifar10/`：CIFAR-10，首次运行自动下载，也可按 `data/README.md` 从 `/workspace/DataSet` 复制。
- `data/custom-digits-balanced/`：自定义数据课从 MNIST 导出的 `train/<类别>` 文件夹，脚本自动生成。
  早期版本要求的 LEDNUM 已无公开可用下载，本课用同样的目录结构演示自定义数据集，**不宣称 LED 场景精度**。
- `assets/`：notebook 内嵌「预期输出」引用的图片。
- `outputs/<实验名>/`：权重、曲线、混淆矩阵、`metrics.json`（训练历史及评估指标）、推理配置和批量预测 CSV。
- `confusion_matrix.png`, `top_errors.png`, `high_confidence_errors.png` 保存在对应实验目录。后两张图仅在有错判时生成。

## 运行

```bash
# 从仓库根目录运行
uv sync --locked
uv run --locked python english/scripts/execute_and_save.py --group vision --language zh-CN
uv run --locked python scripts/embed_expected_outputs.py --module 01-cv-image-classification
# 只跑独立工作台时，在执行命令末尾加 --notebook 05-image-classification-studio
```

本机实测分数和运行环境见[图像分类实跑报告](../english/reports/README.md#image-classification-project-run-2026-12-10)。环境见[环境准备](../docs/environment-setup.zh-CN.md)，数据见[数据获取](../docs/datasets.zh-CN.md)。
