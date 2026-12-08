# 中文情感分析

中文课程（母本） · [English mirror](../english/03-nlp-sentiment-analysis/README.md) · [中文总览](../README.zh-CN.md)

## 从 Notebook 开始

两条路线的课件集中在 [notebooks/](notebooks/)。先选一条路线，按编号完成前三课。已学过图像分类的 PyTorch 课，可以沿用熟悉的框架。想对照 PaddlePaddle 的训练接口时，完成一条路线后再切换。两条路线共用中文语料，分别保存权重和结果。

| 课次 | PyTorch | PaddlePaddle | 学习重点 |
| --- | --- | --- | --- |
| 01 NLP 基础 | [打开 Notebook](notebooks/pytorch/01-nlp-overview.ipynb) | [打开 Notebook](notebooks/paddle/01-nlp-overview.ipynb) | 查看情感标签，分词并把评论编码为 token ID |
| 02 词向量 | [打开 Notebook](notebooks/pytorch/02-word-embeddings.ipynb) | [打开 Notebook](notebooks/paddle/02-word-embeddings.ipynb) | 训练词向量，用近邻和二维投影观察词之间的关系 |
| 03 LSTM 情感分类 | [打开 Notebook](notebooks/pytorch/03-lstm-sentiment.ipynb) | [打开 Notebook](notebooks/paddle/03-lstm-sentiment.ipynb) | 训练和评估情感分类器，查看评论预测 |
| 04 可选，预训练模型推理 | [打开 Notebook](notebooks/pytorch/04-pretrained-chinese-sentiment.ipynb) | 使用同一份 PyTorch Notebook | 用京东评论二分类检查点做推理，对照从头训练的 LSTM |

Notebook 内嵌了实跑「预期输出」与相关配图，清除 Jupyter 原生输出后仍可对照。

## 数据与分词

- 数据集：ChnSentiCorp 中文评论，标签 `负面=0`、`正面=1`。
- 分词：jieba 词级切分，**不使用停用词表**（“不”“没”被删掉情感就会反过来）。
- 划分：官方 `train.tsv` 按标签各留 20% 作验证集；最终评估使用带标签的官方 `dev.tsv`。
  发行包里的 `test.tsv` 只有 `qid` 与文本、没有标签，本仓库不对无标签数据算准确率。
- 预处理与英文课程共用同一套接口：`../common/sentiment_cn.py` 提供
  `load_reviews / tokenize / build_vocab / encode / LABELS`，与
  `../english/common/course_data.py` 一一对应，因此两侧 notebook 的单元结构能够逐格对齐。

词向量课的中文版额外打印绘图字体，以便确认中文标签能正常显示。两版都在同一单元展示投影图。

## 与英文课程的关系

`notebooks/pytorch/` 与 `notebooks/paddle/` 与英文侧同名课程逐单元对应：单元数量与训练逻辑一致，
中文讲解 + 中文控制台输出 + 中文图表；数据与分词按上面说明使用中文语料。本模块是母本：英文镜像由
`../scripts/build_chinese_course.py`（译文表 `../scripts/course_en.py`，以中文原文为键）派生，改课前先看 `../AGENTS.md` 的 Migration status。
可选预训练课两侧各自如实命名：中文侧 `04-pretrained-chinese-sentiment.ipynb` 用京东评论二分类检查点，
英文侧 `04-pretrained-english-sentiment.ipynb` 用 SST-2 检查点，配对关系登记在 `scripts/check_parity.py` 的别名表。

两条路线共用 `data/`，产物分别写入 `outputs/pytorch/` 与 `outputs/paddle/`；不要在两个内核里同时跑数据准备。

## 运行

在仓库根目录执行。PowerShell 启动器可用 `./start-notebooks.ps1 -Language zh-CN -Module pytorch` 打开 PyTorch 路线，Paddle 路线把模块名换成 `paddle`。

```bash
uv run python english/scripts/execute_and_save.py --group pytorch --language zh-CN
uv run python english/scripts/execute_and_save.py --group paddle  --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```

现行中文 Paddle 课只用到
`paddlepaddle` + `gensim`，在仓库根环境里可直接运行。

## 路线说明

[PyTorch 路线](notebooks/pytorch/README.md) · [PaddlePaddle 路线](notebooks/paddle/README.md)
