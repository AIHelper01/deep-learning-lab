# Deep Learning Lab | AI 应用场景实验室

**先选要解决的问题，再选模型。** 从表格预测、图片识别到视频计数和评论分析，每个案例都有可打开的 Notebook、真实运行输出和验收方法。

**Start with the task, not the algorithm.** Each case has a runnable notebook, recorded results, and a clear way to check what worked.

[中文课程与学习入口](README.zh-CN.md) · [English course](english/README.md)

**第一次开始／First lab:** [中文新手指南](docs/first-lesson.zh-CN.md) · [English beginner guide](docs/first-lesson.md)

## Pick a scenario | 选一个应用场景

| Application | What the model returns | Open the lesson | Launcher module |
| --- | --- | --- | --- |
| Predict a number from a table: vehicle fuel economy · 用表格预测数值 | Weight, horsepower, model year and other attributes → miles per gallon (MPG) | [中文](00-ml-regression/notebooks/01_Auto-MPG-Regression.ipynb) · [EN](english/00-ml-regression/notebooks/01_Auto-MPG-Regression.ipynb) | `regression` |
| Predict a category from a table: Titanic · 用表格预测类别 | Passenger attributes such as age, class and fare → survived or not | [中文](00-ml-classification/notebooks/01_Titanic-Case.ipynb) · [EN](english/00-ml-classification/notebooks/01_Titanic-Case.ipynb) | `ml` |
| Recognize an image category: digits and color objects · 从图片认类别 | One image → one digit or object class | [中文](01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) · [EN](english/01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) | `vision` |
| Locate an object: rock, paper, scissors · 在图片里找目标 | One image → zero or more gesture boxes with classes and scores | [中文](02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) · [EN](english/02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) | `detection` |
| Count events in a video: vehicle crossings · 从视频数事件 | Video and a counting line → crossing counts by direction and vehicle class | [中文](02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb) · [EN](english/02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb) | `detection` |
| Read the tone of a review: sentiment classification · 读评论的语气 | One review → positive or negative, with model scores | [中文](03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb) · [EN](english/03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb) | `pytorch` |

## Read, run, or go deeper

- **Read the results first:** Open a notebook and look for its saved expected outputs and figures.
- **Run a case locally:** From the repository root in PowerShell, use `./start-notebooks.ps1 -Language en -Module regression`. Use `zh-CN` for Chinese, or replace `regression` with the flag in the table. Both editions use one locked uv environment.
- **Follow a route:** [中文学习路线](docs/learning-path.zh-CN.md) · [English learning paths](docs/learning-path.md) · [Environment](docs/environment-setup.md) · [Data sources and setup](docs/datasets.md).
- **Check the evidence:** [Recorded runs and limitations](english/reports/README.md). Saved scores describe the listed datasets and settings, not production performance.

## Project layout

`notebooks/` holds the lessons; `assets/` holds figures; `data/` has dataset guides and local input files; `outputs/` stores local runs and checkpoints. The Chinese notebooks at the repository root are the source lessons and `english/` holds the English edition. The language-specific text datasets are separate.

[Dataset formats and inspection](english/02-cv-object-detection/dataset-formats/README.md) is a standalone topic. For editing and verification, see [project maintenance notes](AGENTS.md).
