# 学习路线

[中文应用总览](../README.zh-CN.md) · [English](learning-path.md)

**没跑过 Notebook？** 先看[新手实验指南](first-lesson.zh-CN.md)。

![第一次做实验的四步路线](assets/first-lesson-zh-1.svg)

| 我想学 | 推荐顺序 |
| --- | --- |
| 用表格做预测 | [Auto MPG 回归](../00-ml-regression/README.md) → [泰坦尼克号分类](../00-ml-classification/README.md)。两课都是 00，可独立完成；先学回归便于区分「误差有多大」和「标签判没判对」。 |
| 让模型看图和看视频 | [MNIST 手写数字](../01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) → [彩色图像与迁移学习](../01-cv-image-classification/README.md) → [YOLO11n 手势检测](../02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) → [YOLO26 车辆过线](../02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb)。先认类别，再找位置，最后跨帧计事件。 |
| 读懂一条评论的情感 | [分词导读](../03-nlp-sentiment-analysis/notebooks/01-nlp-overview.ipynb) → [词向量化](../03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb) → [LSTM 上下文编码](../03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb)。PyTorch 主线，不需要先学视觉。 |

## 一次实验做到哪里算完成？

说清输入、输出和真实答案；区分训练、选模型和最终验收的数据；用和任务对应的指标，再看一个错例；有权重或 Pipeline 的课，重载后做一次预测。比较两个方案时说明哪些条件相同、哪些一起变了。无标签输入可以出结果，不能算准确率。

[标注格式与可视检查](../02-cv-object-detection/dataset-formats/README.md)可单独学习。想试自定义图像文件夹、训练工作台或现成文本模型，从各模块 README 的选学入口开始。
