# 中文情感分析

中文课程（母本） · [English mirror](../english/03-nlp-sentiment-analysis/README.md) · [中文总览](../README.zh-CN.md)

**应用场景：给评论做情感初筛。** 输入一条评论，输出正面／负面和分数。模型不是在提取投诉主题，也不能保证看懂否定、讽刺或褒贬混合的评论。

第一次做实验？先看[怎么跑一条样本和读图](../docs/first-lesson.zh-CN.md)。

## 从 Notebook 开始

**PyTorch 教学主线：先词向量化，再上下文编码。** 第 01 课只做准备；第 04 课是选学，不是第 03 课训练的继续。

| 顺序 | 学什么 | 产物 |
| --- | --- | --- |
| [01 导读：分词](notebooks/01-nlp-overview.ipynb) | 观察评论、标签、否定词 | 保留顺序的 token |
| [02 第一段：词向量化](notebooks/02-word-embeddings.ipynb) | 词 → ID → Word2Vec 查表，观察取平均为何丢语序 | 每个词的 64 维向量 |
| [03 第二段：上下文编码与情感分类](notebooks/03-lstm-sentiment.ipynb) | 双向 LSTM 读序列，拼接状态再分类 | 一条评论的 128 维表示和两个情感分数 |
| [04 选学：用现成模型推理](notebooks/04-pretrained-chinese-sentiment.ipynb) | 体验京东评论检查点 | 另一模型的预测，不参与 LSTM 评分 |


Notebook 内嵌了实跑「预期输出」与相关配图，清除 Jupyter 原生输出后仍可对照。

## 数据与分词

- **中文：ChnSentiCorp 中文评论**（以酒店点评为例），标签 `负面=0`、`正面=1`。清洗后训练／验证／留出是 **6,339／1,584／856** 条；课堂 LSTM 实际取 **4,000／1,000／856** 条。英文版独立使用 IMDb 英文影评。
- 分词：jieba 词级切分，**不使用停用词表**（“不”“没”被删掉情感就会反过来）。
- 划分：官方 `train.tsv` 按标签各留 20% 作验证集；最终评估使用带标签的官方 `dev.tsv`。
  发行包里的 `test.tsv` 只有 `qid` 与文本、没有标签，本仓库不对无标签数据算准确率。
- 预处理与英文课程共用同一套接口：`../common/sentiment_cn.py` 提供
  `load_reviews / tokenize / build_vocab / encode / LABELS`，与
  `../english/common/course_data.py` 一一对应，因此两侧 notebook 的单元结构能够逐格对齐。

词向量课的中文版额外打印绘图字体，以便确认中文标签能正常显示。两版都在同一单元展示投影图。

## 新手先跟一条评论走一遍

从「房间不干净」开始：**分词**决定模型能看到哪些片段，**词表**把片段换成编号，**词向量**把编号变成可学习的数字，LSTM 再按顺序读进去。「不」不能随手删掉，否则含义可能反过来。没见过的词会变成未知标记；训练词表只用训练数据，验证集和测试集不能补词进去。

看到「房间干净，但是服务很差」这类混合评论时，先判断为什么人也可能有分歧，再看它的真实标签和预测。用验证集比较改法，用带标签的评估集给最终分数。没有真实标签的评论只能给预测，不能说预测正确。

## 与英文课程的关系

PyTorch 课件与英文侧逐单元对应：单元数量与训练逻辑一致，
中文讲解 + 中文控制台输出 + 中文图表；数据与分词按上面说明使用中文语料。本模块是母本：英文镜像由
`../scripts/build_chinese_course.py`（译文表 `../scripts/course_en.py`，以中文原文为键）派生，改课前先看 `../AGENTS.md` 的 Migration status。
可选预训练课两侧各自如实命名：中文侧 `04-pretrained-chinese-sentiment.ipynb` 用京东评论二分类检查点，
英文侧 `04-pretrained-english-sentiment.ipynb` 用 SST-2 检查点，配对关系登记在 `scripts/check_parity.py` 的别名表。

中英文各自读取本语言的语料，权重和结果分别保存。中文产物写入 `outputs/pytorch/`。

词向量和 LSTM 的冒烟产物各写入独立的 `*-smoke/`，不覆盖课堂正式权重。LSTM 第 7 节用验证选出的同一权重，补充多数类参考线、混淆矩阵、各类指标及两条高分错判。第 04 课固定了实测的京东模型版本；首次运行需要下载，缓存完整后可用 `HF_HUB_OFFLINE=1` 复现。

## 运行

在仓库根目录执行。PowerShell 启动器可用 `./start-notebooks.ps1 -Language zh-CN -Module pytorch` 打开情感分类课。

```bash
uv run python english/scripts/execute_and_save.py --group pytorch --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```


## 路线说明

[PyTorch 路线](notebooks/README.md)
