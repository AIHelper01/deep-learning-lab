# Deep Learning Lab

Deep learning lessons written in Chinese first, with an English mirror of every current lesson: the same lessons cell by cell, in English prose, with English output, and Chinese datasets where the language matters. The Chinese notebooks at the repository root are the masters. The [English course map](english/README.md) lists the corresponding lessons.

[中文课程（母本）](README.zh-CN.md) · [English course](english/README.md)

## Start here

From the repository root in PowerShell:

```powershell
.\start-notebooks.ps1 -Language en -Module vision
```

The repository root holds the Chinese masters, so the bare launcher opens **Chinese image
classification**; pass `-Language en` for the English edition. The launcher syncs the uv project in
the repository root and opens JupyterLab. English learners can start with
[LeNet on MNIST](english/01-cv-image-classification/notebooks/01-lenet-mnist.ipynb).

```powershell
.\start-notebooks.ps1 -Language en -Module pytorch
.\start-notebooks.ps1 -Language en -Module paddle
.\start-notebooks.ps1 -Language en -Module detection
.\start-notebooks.ps1 -Language zh-CN -Module vision
```

The course is **one uv project: the repository root**. English requires uv (or `python -m uv`); `uv sync` there installs all four modules for both language editions into one `.venv`, and first setup may download Python and dependencies. The saved outputs quoted inside the notebooks were produced by that same root `.venv` (2026-12-08, default classroom parameters, both language editions). The retired classroom interpreter `~/env_dl_uv` carries the same locked versions and is kept only as provenance for the earlier run, so nothing executes there any more; see [setup](docs/environment-setup.md).

Execute a lesson and keep its real output with:

```bash
uv sync                                        # once, in the repository root
uv run python english/scripts/execute_and_save.py --group vision            # English
uv run python english/scripts/execute_and_save.py --group vision --language zh-CN
uv run python scripts/embed_expected_outputs.py                              # quote results back into the notebooks
```

## Course

| Module | Chinese course (master) | English course (mirror) |
|---|---|---|
| Machine learning · Classification | [泰坦尼克号生存预测 Notebook](00-ml-classification/README.md#从-notebook-开始) | [Titanic survival prediction notebook](english/00-ml-classification/README.md#start-with-the-notebook) |
| Image classification | [图像分类](01-cv-image-classification/README.md) | [LeNet, MNIST, CIFAR-10, ResNet18, custom folders](english/01-cv-image-classification/README.md) |
| Object detection | [目标检测 Notebook](02-cv-object-detection/README.md#从-notebook-开始) | [Object detection notebooks](english/02-cv-object-detection/README.md#start-with-the-notebooks) |
| Sentiment analysis | [情感分析 Notebook](03-nlp-sentiment-analysis/README.md#从-notebook-开始) | [Sentiment analysis notebooks](english/03-nlp-sentiment-analysis/README.md#start-with-the-notebooks) |

Follow the [learning path](docs/learning-path.md), [environment setup](docs/environment-setup.md), and [dataset guide](docs/datasets.md).

## Language compatibility

English is the default documentation language; the root launcher defaults to `zh-CN` because the Chinese lessons at the repository root are the masters. English lessons remain in `english/`; the Chinese modules retain their existing root-level paths so existing notebooks, environments, and local data continue to work. Choose a course by language; changing language does not translate a notebook or switch its dataset in place.

Classification/NLP keep language-specific data processing, vocabularies and caches, and sentiment datasets differ by language, while detection shares YOLO26n and the official RPS v1 export; see the [adaptation map](english/docs/adaptation-map.md). Both languages now run in the same interpreter, and every delivered notebook on both sides was re-executed in it on 2026-12-08. Model outputs always stay separate by language.

## Validation and maintenance

Every current lesson notebook (14 per language) carries outputs from a real kernel run in the repository root
`.venv`, quoted back into the notebook as `**Expected output:**` / `**预期输出：**` blocks and `assets/*.png` figures.
YOLO26n detection runs on the official exports: rock-paper-scissors v1 reached test mAP50 0.9537 / mAP50-95 0.7601
in the ten-epoch lesson run (identical in both language editions), and the vehicle-counting lesson reached test
mAP50 0.7017 / mAP50-95 0.4012 with real tracking whose line-crossing total and per-class counts
matched the video's ground truth (one backward crossing was credited to the forward direction). Classroom runs use Apple Silicon MPS in the
single course environment; CUDA has not been validated. Historical mirror scores describe a different
dataset. See [execution evidence and limits](english/reports/README.md).

- `scripts/check_docs_assets.py`: local link reachability, heading anchors, zero remote images, `assets/<name>-<index>` naming, bilingual `docs/` pairing, and - across every live document, notebook and kernelspec - no leftover command or kernel pointing at a retired interpreter.
- `english/scripts/verify_saved_outputs.py`: every delivered notebook on both sides executed, no saved errors.
- `english/common/`: shared data preparation.
- `english/scripts/`: authoring, execution, and validation tools.
- `english/reports/`: saved validation evidence.
- `docs/migration/`: historical reorganization records; paths describe that migration.
- Module `data/` and `outputs/`: local datasets and experiment artifacts, excluded from Git.

Edit delivered notebooks in place to preserve their saved outputs. English authoring scripts are maintenance tools, not the course startup command.

## How the two languages stay aligned

- The Chinese lessons at the repository root are the masters, and `english/` holds the derived mirrors; a mirror records its source in `metadata.derived_from`. Edit the Chinese notebook, then regenerate the English side with `scripts/build_english_course.py`, whose tables key on exact Chinese text so an unmirrored edit fails the build instead of leaving stale English prose.
- Migration caveat: all vision and NLP lessons are now Chinese-mastered - `scripts/build_chinese_course.py` derives their English mirrors from the Chinese lessons through the Chinese-keyed tables in `scripts/course_en.py` (the script name is historical; it writes only under `english/`). Only `english/02-cv-object-detection/dataset-formats/` is still English-authored, with the Chinese guide mirroring it - see Migration status in [AGENTS.md](AGENTS.md).
- The Chinese NLP lessons are not a translation of IMDb: they train on ChnSentiCorp Chinese reviews with jieba segmentation via `common/sentiment_cn.py`, which keeps the English module's loader interface.
- `CHINESE_COURSE_ROOT` marks the Chinese course root; `scripts/check_parity.py` checks ASCII paths, one-to-one file pairing, cell counts per notebook, and the language of user-visible output, and records every exception with a reason. Committed `README.md` files inside `data/` and `outputs/` count as course documents and must pair as well, so a route folder cannot exist on one side only.
- `scripts/embed_expected_outputs.py` writes each executed run back into its notebook as `**Expected output:**` / `**预期输出：**` blocks plus `assets/<notebook>-N.png` figures, so a cleared notebook still shows real results.
- The original Chinese detection notebook stays in `02-cv-object-detection/notebooks/` next to the current lesson (reference
  only; never executed, and registered in `HISTORY_IN_NOTEBOOKS` so it is excluded from pairing and validation).

## Practical module folders

Machine-learning classification, image classification, object detection, and sentiment analysis use the same folder layout in both languages.

| Folder | Purpose |
| --- | --- |
| `notebooks/` | Main lesson entry. Sentiment analysis has `pytorch/` and `paddle/` routes inside it |
| `assets/` | Figures referenced by lessons and expected outputs. Sentiment-analysis filenames begin with the framework name |
| `data/` | Dataset setup guides and local datasets |
| `outputs/` | Run artifacts such as checkpoints and metrics, separated by language and, for sentiment analysis, by framework |

## Data: stage once, then copy or import per module

The Titanic module includes its two lesson CSV files. The other datasets live outside Git. The classroom mirror is a DataSet staging folder - `/workspace/DataSet` on the class
machine, with one subfolder per family (`yolo/`, `cvdata/`, `nlp/`, ...) - and each module keeps its real data under
its own `data/` directory. Every module `data/README.md` documents both routes for each dataset: the **cp method**
(copy the staged archive or unpacked folder into the module, or hand it to the module's importer) and the **download
method** (source page, format to select, and where to save the archive).

| Staging location | Module destination |
|---|---|
| `/workspace/DataSet/cvdata/MNIST`, `.../CIFAR10` | `01-cv-image-classification/data/`, `english/01-cv-image-classification/data/` |
| `/workspace/DataSet/yolo/*.zip` | imported into `english/02-cv-object-detection/data/` (shared, read-only) |
| `/workspace/DataSet/nlp/imdb`, `.../ChnSentiCorp` | `03-nlp-sentiment-analysis/data/`, `english/03-nlp-sentiment-analysis/data/` |

Full catalogue, licences, hashes and classroom subsets: [dataset guide](docs/datasets.md) ·
[中文数据说明](docs/datasets.zh-CN.md).

## Dataset formats and inspection

[YOLO / VOC / COCO conversion and Xiaotudui Labs](english/02-cv-object-detection/dataset-formats/README.md) is a separate topic alongside model lessons.
