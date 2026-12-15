# 深度学习实验室：AI 应用场景

[项目总览](README.md) · [English course](english/README.md)

这不是一份算法目录。你可以从一个实际问题开始：**要预测数字还是类别？要找到目标的位置，还是统计它在视频里发生了几次？** 每个案例都给出输入、输出和验收方法。

**第一次做？** 打开[新手实验指南](docs/first-lesson.zh-CN.md)，看看怎么跟一条样本走完整个实验。

## 六个可动手的场景

| 场景 | 输入 → 输出 | 怎么验收 | 入口 |
| --- | --- | --- | --- |
| 用表格预测数值：汽车燃油经济性 | 车重、马力、年份等 → 每加仑行驶里程（MPG） | 看平均差了多少 MPG（MAE），再看残差；不是拿旧车数据给新车定油耗。 | [Notebook](00-ml-regression/notebooks/01_Auto-MPG-Regression.ipynb) · [模块说明](00-ml-regression/README.md) |
| 用表格预测类别：泰坦尼克号 | 年龄、舱等、船票等乘客信息 → 生还／未生还 | 留出集看准确率，训练集的交叉验证看混淆矩阵；无标签乘客只输出预测。 | [Notebook](00-ml-classification/notebooks/01_Titanic-Case.ipynb) · [模块说明](00-ml-classification/README.md) |
| 从图片认类别：手写数字／彩色物体 | 一张图 → 一个数字或物体类别 | 看混淆矩阵和错图。MNIST 只认单个数字，不是整张表单 OCR。 | [Notebook](01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) · [模块说明](01-cv-image-classification/README.md) |
| 在图片里找目标：石头剪刀布 | 一张图 → 零或多个手势框，每框有类别和分数 | 框准与类别对分开看；用留出集 mAP，不能拿三张图算整体效果。 | [Notebook](02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) · [模块说明](02-cv-object-detection/README.md) |
| 从视频数事件：车辆过线 | 视频和一条线 → 分方向、分车型的过线数 | 看方向和车型，不只看总数；有真值的合成片不等于实路测试。 | [Notebook](02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb) · [模块说明](02-cv-object-detection/README.md) |
| 读评论的语气：情感分类 | 一条评论 → 正面／负面及分数 | 在带标签的留出集上评分，并单独看否定和转折的错例。 | [Notebook](03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb) · [模块说明](03-nlp-sentiment-analysis/README.md) |

## 不知道从哪里开始？

- **做表格任务**：先做 Auto MPG 回归，看「一个数值预测差了多少」；再做泰坦尼克号分类，看「把哪一类判错了」。两个 00 案例并行，可以单独学。
- **做视觉任务**：手写数字先走完一次训练；彩色图片用较复杂的 CIFAR-10 看旧方案和迁移学习的表现；需要知道目标位置再做手势检测，需要跨帧计事件再做车流量。
- **做文本任务**：先分词，再把词转成向量，最后由双向 LSTM 结合上下文判断情感。可以直接学，不要求先学视觉。预训练评论模型的推理课是选学。

**讲课时每节课都走四步：** 先说这件事的输入和输出 → 看一条样本 → 跑主线并读结果 → 最后才做调参、换模型或换数据。代码注释重点讲为什么这样做，不必跟着每行念。

## 怎么使用

- **只看结果**：直接打开 Notebook，读已保存的「预期输出」和图，不用先安装环境。
- **动手复现**：选一课，按该模块的数据说明准备材料；从仓库根目录打开，不需要每门课单独创建环境。
- **换自己的数据**：先检查标签、单位或计数规则是否仍成立；没有真实标注时，可以展示预测，但不能报告准确率。

在仓库根目录用 PowerShell 启动，以下以回归为例：

```powershell
./start-notebooks.ps1 -Language zh-CN -Module regression
```

将模块换成 `ml`（分类）、`vision`（图像分类）、`detection`（手势与车流量）、`pytorch`（情感分类）。中文情感用 ChnSentiCorp，英文用 IMDb；流程对应，语料和成绩不混用。

[学习路线](docs/learning-path.zh-CN.md) · [环境准备](docs/environment-setup.zh-CN.md) · [数据获取](docs/datasets.zh-CN.md) · [实跑报告](english/reports/README.md)
