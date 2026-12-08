# PaddlePaddle 情感分析路线

[全部情感分析 Notebook](../../README.md#从-notebook-开始)

1. [自然语言处理综述](01-nlp-overview.ipynb)
2. [词向量](02-word-embeddings.ipynb)
3. [LSTM 情感分类](03-lstm-sentiment.ipynb)

在 notebook 里以 `notebooks/paddle/` 为工作目录顺序运行即可：数据在 `../../data/`，产物写入
`../../outputs/paddle/`。数据是 ChnSentiCorp 中文评论，分词用 jieba（详见[模块说明](../../README.md)）。
首次运行会下载数据集。可选的预训练推理课使用 [PyTorch Notebook](../pytorch/04-pretrained-chinese-sentiment.ipynb)。

在仓库根目录执行，保留真实输出：

```bash
uv run python english/scripts/execute_and_save.py --group paddle --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```

本路线与 `../../../english/03-nlp-sentiment-analysis/notebooks/paddle/` 逐单元对应，训练逻辑一致；英文镜像由中文母本派生。
[环境准备](../../../docs/environment-setup.zh-CN.md) · [数据获取](../../../docs/datasets.zh-CN.md)
