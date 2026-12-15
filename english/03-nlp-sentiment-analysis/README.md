# English sentiment analysis

[Chinese course](../../03-nlp-sentiment-analysis/README.md) · [Project](../README.md)

**Application: triage reviews by sentiment.** A review goes in; a positive or negative label and scores come out. This does not extract complaint topics or reliably understand negation, sarcasm or mixed feedback.

First lab? [Read one example and learn how to read the charts](../../docs/first-lesson.md).

## Start with the notebooks

**PyTorch teaching path: word vectorization first, contextual encoding next.** Lesson 01 is preparation. Lesson 04 is optional and does not continue training the LSTM.

| Order | What you learn | What comes out |
| --- | --- | --- |
| [01 Preparation: tokenization](notebooks/01-nlp-overview.ipynb) | Inspect reviews, labels and negation | An ordered token sequence |
| [02 Stage 1: word vectorization](notebooks/02-word-embeddings.ipynb) | Token → ID → Word2Vec lookup; see how averaging loses word order | A 64-dimensional vector per token |
| [03 Stage 2: contextual encoding and classification](notebooks/03-lstm-sentiment.ipynb) | Read both directions with an LSTM and classify the result | A 128-dimensional review representation and two scores |
| [04 Optional: run a pretrained model](notebooks/04-pretrained-english-sentiment.ipynb) | Try a separate SST-2 checkpoint | Predictions from another model, not LSTM test scores |


The notebooks include expected outputs and figures from recorded runs. They remain visible after clearing Jupyter outputs.

This PyTorch lesson uses Stanford IMDb English movie reviews with `negative=0`, `positive=1`. The prepared train/validation/test sets contain **19,922 / 4,980 / 24,676** reviews. The recorded LSTM classroom run uses **4,000 / 1,000 / 1,000**. The Chinese course uses ChnSentiCorp independently.

## Data and tokenizer

Prepared reviews live under `data/imdb/`. Model weights and results live under `outputs/pytorch/`, separate from the Chinese course.

The optional pretrained-model lesson uses the PyTorch environment and an English SST-2
checkpoint. It is a separate inference demonstration, not a substitute for training LSTM.

The Chinese word-embedding lessons also print the font selected for Chinese plot labels. Both editions show the projection at the same step.

## Follow one review through the model

Take “the room is not clean.” **Tokenisation** decides which pieces the model sees. The **vocabulary** maps those pieces to IDs. **Embeddings** turn the IDs into learnable numbers, and the LSTM reads them in order. Dropping “not” can reverse the meaning. Unseen words become an unknown token. Build the vocabulary from training text only.

For a mixed review like “clean room, but terrible service,” ask why people might disagree, then compare the true label and the model prediction. Compare changes on validation data and report the final score on labeled evaluation data. For a review with no true label, you can report the prediction, but cannot say whether it was correct.

## Relationship to the Chinese course

The Chinese lessons in `03-nlp-sentiment-analysis/` pair one file per file with these notebooks. The
English edition is generated from the Chinese masters by `scripts/build_chinese_course.py`.
The Chinese route trains on ChnSentiCorp reviews segmented with jieba through
`common/sentiment_cn.py`, which keeps this course's loader interface, and its optional
pretrained lesson uses a Chinese checkpoint fine-tuned on JD shopping reviews. The name
difference is deliberate and recorded as an alias in `scripts/check_parity.py`.

Word2Vec and LSTM smoke runs use separate `*-smoke/` directories and do not replace classroom checkpoints. LSTM Section 7 uses the same validation-selected checkpoint to report a majority-class reference, a confusion matrix, per-class metrics, and two high-scoring errors. Lesson 04 pins the verified SST-2 revision; the first run needs a download, then `HF_HUB_OFFLINE=1` works with the complete cache.

## Run

Open the PyTorch notebooks top to bottom, or execute a whole lesson from the command line and
keep its real output. Run the commands from the repository root. In PowerShell,
use `./start-notebooks.ps1 -Language en -Module pytorch`.

```bash
uv run python english/scripts/execute_and_save.py --group pytorch
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```

[Dataset provenance](../docs/datasets.md) · [Environment setup](../docs/environment-setup.md)

## Route notes

[PyTorch route](notebooks/README.md)
