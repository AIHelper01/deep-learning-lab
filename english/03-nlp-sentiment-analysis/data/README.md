# IMDb English sentiment data

**Source:** [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) · [Archive](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz).

English movie reviews support positive/negative sentiment classification, Word2Vec, and LSTM lessons. The PyTorch lessons read the prepared records: `0=negative`, `1=positive`. The source unlabeled portion is not used.

Run an embeddings or LSTM notebook to download and prepare data. `common/course_data.py` removes HTML, exact text duplicates, CJK-containing text, and empty English token sequences; validation comes from source training data with seed 42. Vocabulary is fitted on training text only. Classroom runs use balanced subsets; consult notebook limits and provenance for actual counts.

Local files are `data/imdb/train.jsonl`, `validation.jsonl`, `test.jsonl`, and `provenance.json` under this module. Keep the archive README and cite Maas et al. (2011). Chinese ChnSentiCorp data and vocabularies are separate.

See the [dataset catalog](../../../docs/datasets.md#imdb) and [preparation details](../../docs/datasets.md#english-sentiment-analysis). Pretrained DistilBERT is a separate model resource; it does not replace the IMDb training data. Data files are excluded from Git.

## From DataSet staging (cp method)

```bash
# From the repository root, stage the original archive, then let the notebook expand it into jsonl + provenance.json
mkdir -p data/imdb
cp /workspace/DataSet/nlp/imdb/aclImdb_v1.tar.gz data/imdb/
```

## Download method

`curl -LO https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz` (SHA-256 recorded in `/workspace/DataSet/nlp/DOWNLOAD.md`) into the repository-root `data/imdb/` outside the English edition. Running any embeddings/LSTM notebook prepares the labeled English splits under this module into `train.jsonl`, `validation.jsonl`, `test.jsonl` and writes `provenance.json`; re-running reuses the staged archive without another download.
