# PyTorch 情感分析路线

[全部情感分析 Notebook](../README.md#从-notebook-开始)

- [01 导读：先分词](01-nlp-overview.ipynb)。看一条评论如何切成有顺序的 token。
- [02 第一段：词向量化](02-word-embeddings.ipynb)。用 ID 查 Word2Vec 表，一个词得到 64 维向量。平均后，词相同但顺序不同的两句话会变成同一个表示。
- [03 第二段：上下文编码与情感分类](03-lstm-sentiment.ipynb)。LSTM 从两个方向读入词向量，合成 128 维评论表示，再判断情感。本课从头训练自己的嵌入层，不需要上一课的 Word2Vec 文件。
- [04 选学：直接推理](04-pretrained-chinese-sentiment.ipynb)。京东评论检查点，任务独立，不参与 LSTM 成绩。

在 notebook 里以 `notebooks/` 为工作目录顺序运行即可：数据在 `../data/`，产物写入
`../outputs/pytorch/`。数据是 ChnSentiCorp 中文评论，分词用 jieba（详见[模块说明](../README.md)）。
首次运行会下载数据集；可选预训练课会下载中文检查点。

在仓库根目录执行，保留真实输出：

```bash
uv run python english/scripts/execute_and_save.py --group pytorch --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```

本路线与 `../../english/03-nlp-sentiment-analysis/notebooks/` 逐单元对应，训练逻辑一致；英文镜像由中文母本派生。
[环境准备](../../docs/environment-setup.zh-CN.md) · [数据获取](../../docs/datasets.zh-CN.md)
