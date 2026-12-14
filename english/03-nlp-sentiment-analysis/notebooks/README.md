# PyTorch English NLP route

[All sentiment-analysis notebooks](../README.md#start-with-the-notebooks)

- [01 Preparation: tokenize a review](01-nlp-overview.ipynb). Split a review into an ordered sequence of tokens.
- [02 Stage 1: word vectorization](02-word-embeddings.ipynb). Look up one 64-dimensional Word2Vec vector per token. Averaging gives the same representation to two sequences with the same words in a different order.
- [03 Stage 2: contextual encoding and classification](03-lstm-sentiment.ipynb). Read from both directions with an LSTM, form a 128-dimensional review representation and classify it. This lesson trains its own embedding layer and does not require the Word2Vec file.

Use the repository root environment created by `uv sync`. This course uses English IMDb reviews and keeps its outputs separate from the Chinese course. See [setup](../../docs/environment-setup.md).

The Chinese route in `03-nlp-sentiment-analysis/notebooks/` pairs cell by cell with these notebooks. The
Chinese masters generate the English notebooks through `scripts/build_chinese_course.py`. The Chinese route trains on ChnSentiCorp
Chinese reviews segmented with jieba.

The optional [pretrained English transformer](04-pretrained-english-sentiment.ipynb)
uses the same PyTorch environment.
