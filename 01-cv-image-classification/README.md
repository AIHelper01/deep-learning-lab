# 图像分类

中文课程（母本） · [English mirror](../english/01-cv-image-classification/README.md) · [中文总览](../README.zh-CN.md)

采用 PyTorch，依次学习数据准备与复现、张量形状、训练与检查点选择、评估与单图预测。
讲解、控制台输出与图表标签均为中文。

## 四个 Notebook 怎么选

四份正式课件都在 [notebooks/](notebooks/)，按编号学习。每份都保留实跑「预期输出」，清除 Jupyter 原生输出后仍可对照。

| Notebook | 数据与模型 | 和其他课件的区别 |
| --- | --- | --- |
| [01 LeNet 与 MNIST](notebooks/01-lenet-mnist.ipynb) | 灰度手写数字，LeNet 从头训练 | 入门课，走完数据准备、训练、检查点评估和单图预测 |
| [02 LeNet 与 CIFAR-10](notebooks/02-lenet-cifar10.ipynb) | RGB 彩色物体，LeNet 从头训练 | 沿用 LeNet 流程，观察三通道输入和不同类别带来的变化 |
| [03 ResNet18 与 CIFAR-10](notebooks/03-resnet-cifar10.ipynb) | 与 02 同用 CIFAR-10，ResNet18 | 冻结预训练主干，只训练分类头，用同一数据集对照迁移学习与从头训练 |
| [04 LeNet 与自定义图像文件夹](notebooks/04-lenet-custom-data.ipynb) | MNIST 导出为按类别组织的文件夹，LeNet 从头训练 | 重点是用 ImageFolder 加载自定义目录、核对类别索引和生成数据清单 |

四份课件采用同一条学习主线。正文涵盖数据和 EDA、前向维度检查、训练和评估、错误分析、部署准备与单图推理。附录提供可选的继续训练面板。

## 与英文课程的关系

仓库规则是中文课件为母本、`english/` 为派生镜像（见 `../AGENTS.md`），本模块已完全按此方向工作：
`../scripts/build_chinese_course.py` 以中文原文为键（译文表 `../scripts/course_en.py`）
从本模块派生 `../english/01-cv-image-classification/notebooks/` 的英文镜像。两侧单元数量、实验配置、随机种子、
训练逻辑完全一致，只有讲解语言、控制台文案、图表标签和类别名（`零…九`、`飞机…卡车`）不同。
改课之前先读 `../AGENTS.md` 的 Migration status，不要在错误的方向上重新生成。
中文图表字体由 `../common/course_zh.py` 探测并设置。

## 数据与输出

- `data/MNIST/raw/`：MNIST 原始数据（首次运行也会自动下载）。
- `data/cifar10/`：CIFAR-10，首次运行自动下载，也可按 `data/README.md` 从 `/workspace/DataSet` 复制。
- `data/custom-digits-balanced/`：自定义数据课从 MNIST 导出的 `train/<类别>` 文件夹，脚本自动生成。
  早期版本要求的 LEDNUM 已无公开可用下载，本课用同样的目录结构演示自定义数据集，**不宣称 LED 场景精度**。
- `assets/`：notebook 内嵌「预期输出」引用的图片。
- `outputs/<实验名>/`：权重、曲线、混淆矩阵与 `metrics.json`。

## 运行

```bash
# 在本模块 notebook 内直接运行；或用命令行整本执行并保留真实输出
uv run python ../english/scripts/execute_and_save.py --group vision --language zh-CN
uv run python ../scripts/embed_expected_outputs.py --module 01-cv-image-classification
```

环境见[环境准备](../docs/environment-setup.zh-CN.md)，数据见[数据获取](../docs/datasets.zh-CN.md)。
