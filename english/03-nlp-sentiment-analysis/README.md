# English sentiment analysis

[Chinese course](../../03-nlp-sentiment-analysis/README.md) · [Project](../README.md)

## Start with the notebooks

Both routes are under [notebooks/](notebooks/). Choose one and complete lessons 01–03 in order. PyTorch continues from the image-classification module. Use PaddlePaddle to explore the same workflow with a different framework. Both routes share the English dataset and save their own weights and results.

| Lesson | PyTorch | PaddlePaddle | What you will do |
| --- | --- | --- | --- |
| 01 NLP basics | [Open notebook](notebooks/pytorch/01-nlp-overview.ipynb) | [Open notebook](notebooks/paddle/01-nlp-overview.ipynb) | Inspect sentiment labels, tokenize reviews, and encode them as token IDs |
| 02 Word embeddings | [Open notebook](notebooks/pytorch/02-word-embeddings.ipynb) | [Open notebook](notebooks/paddle/02-word-embeddings.ipynb) | Train word embeddings and inspect neighbors and a 2D projection |
| 03 LSTM sentiment classification | [Open notebook](notebooks/pytorch/03-lstm-sentiment.ipynb) | [Open notebook](notebooks/paddle/03-lstm-sentiment.ipynb) | Train and evaluate a classifier and inspect its predictions on reviews |
| 04 Optional pretrained inference | [Open notebook](notebooks/pytorch/04-pretrained-english-sentiment.ipynb) | Use the same PyTorch notebook | Run an SST-2 checkpoint and compare its workflow with training an LSTM |

The notebooks include expected outputs and figures from recorded runs. They remain visible after clearing Jupyter outputs.

Both routes use English IMDb movie reviews, the same deterministic data splits, the same
English tokenizer, and `negative=0`, `positive=1`. Framework outputs and weights are separate.

## Data and tokenizer

Raw/prepared reviews live under data/. Experiment artifacts live under outputs/pytorch/
and outputs/paddle/. Do not run dataset preparation concurrently from both kernels.

The optional pretrained-model lesson uses the PyTorch environment and an English SST-2
checkpoint. It is a separate inference demonstration, not a substitute for training LSTM.

The Chinese word-embedding lessons also print the font selected for Chinese plot labels. Both editions show the projection at the same step.

## Relationship to the Chinese course

The Chinese lessons in `03-nlp-sentiment-analysis/` pair one file per file with these notebooks. The
English edition is generated from the Chinese masters by `scripts/build_chinese_course.py`.
The Chinese route trains on ChnSentiCorp reviews segmented with jieba through
`common/sentiment_cn.py`, which keeps this course's loader interface, and its optional
pretrained lesson uses a Chinese checkpoint fine-tuned on JD shopping reviews. The name
difference is deliberate and recorded as an alias in `scripts/check_parity.py`.

## Run

Open one route and run its notebooks top to bottom, or execute a whole lesson from the command line and
keep its real output. Run the commands from the repository root. In PowerShell,
use `./start-notebooks.ps1 -Language en -Module pytorch`, or replace `pytorch` with `paddle` for PaddlePaddle.

```bash
uv run python english/scripts/execute_and_save.py --group pytorch
uv run python english/scripts/execute_and_save.py --group paddle
uv run python scripts/embed_expected_outputs.py --module 03-nlp-sentiment-analysis
```

[Dataset provenance](../docs/datasets.md) · [Environment setup](../docs/environment-setup.md)

## Route notes

[PyTorch route](notebooks/pytorch/README.md) · [PaddlePaddle route](notebooks/paddle/README.md)
