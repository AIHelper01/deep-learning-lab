# PyTorch English NLP route

[All sentiment-analysis notebooks](../../README.md#start-with-the-notebooks)

1. [NLP overview](01-nlp-overview.ipynb)
2. [Word embeddings](02-word-embeddings.ipynb)
3. [LSTM sentiment classification](03-lstm-sentiment.ipynb)

Run both routes in the one environment created by `uv sync` in the repository root; module
directories no longer carry their own dependency files. The two routes share English
IMDb data but keep outputs separate. See [setup](../../../docs/environment-setup.md).

The Chinese route in `03-nlp-sentiment-analysis/notebooks/pytorch/` pairs cell by cell with these notebooks. The
Chinese masters generate the English notebooks through `scripts/build_chinese_course.py`. The Chinese route trains on ChnSentiCorp
Chinese reviews segmented with jieba.

The optional [pretrained English transformer](../pytorch/04-pretrained-english-sentiment.ipynb)
uses the PyTorch environment, including when following the Paddle route.
