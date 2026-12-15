# Dataset preparation and provenance

[Dataset introductions and source catalog](../../docs/datasets.md) · [Chinese guide](../../docs/datasets.zh-CN.md)

Paths in this page are relative to `english/`, unless a command explicitly starts from the repository root.

## Tabular data: Auto MPG and Titanic

- [Auto MPG on Kaggle](https://www.kaggle.com/datasets/uciml/autompg-dataset): see the [module dataset guide](../00-ml-regression/data/README.md). Use 393 labeled rows for fitting and evaluation; five demonstration rows are unlabeled.
- [Titanic on Kaggle](https://www.kaggle.com/competitions/titanic/data): see the [module dataset guide](../00-ml-classification/data/README.md). The original `train.csv` has survival labels; `test.csv` does not. The course scores a holdout from the labeled rows.

## Image classification

MNIST contains handwritten digit images. Labels are displayed as zero through nine.
CIFAR-10 contains images in ten object categories, displayed as airplane, automobile,
bird, cat, deer, dog, frog, horse, ship, and truck.

MNIST uses torchvision's downloader. CIFAR-10 reuses a complete local torchvision dataset
when available, otherwise it uses the [university-published Parquet mirror](https://huggingface.co/datasets/uoft-cs/cifar10).
The mirror revision and SHA-256 values are fixed in common/vision_data.py, and both split
counts and class IDs are checked. The mirror preserves the official 50,000/10,000 split.
The custom-folder lesson exports
MNIST images to English-named folders and writes CSV indexes; it does not require LEDNUM.
The course keeps data in `01-cv-image-classification/data/` and outputs separately.
MNIST is 28 x 28 grayscale with 60,000/10,000 source training/test images; CIFAR-10
is 32 x 32 RGB with 50,000/10,000. These are source sizes, not classroom subset sizes.
The English CIFAR directory is lowercase `cifar10/`; MNIST uses `MNIST/`.

Sources: [MNIST loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html),
[CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).

## English sentiment analysis

Source: [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/),
Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*.

The source contains 25,000 labeled training and 25,000 labeled test reviews.
The PyTorch lessons read prepared IMDb JSONL files under
`03-nlp-sentiment-analysis/data/imdb/`, with `0=negative` and `1=positive` labels. The preparation helper:

1. Downloads the official archive, retaining its source URL and SHA-256.
2. Reads only labeled review files and removes HTML tags.
3. Excludes text containing CJK characters or no English tokens.
4. Removes exact duplicate text across splits.
5. Creates validation data from official training reviews with seed 42.
6. Preserves the official test source for final evaluation.

Counts after filtering are recorded in `data/imdb/provenance.json`. This is a documented
course variant, so results are not directly comparable to unmodified IMDb benchmark scores.
No automated language detector can prove that every word in a review is English; IMDb is
an English-language review corpus, with the explicit checks above. Training tokens are
restricted to English alphabetic words and internal apostrophes.

The default classroom run uses balanced subsets. Set the limits in the notebook to `None`
to use all prepared reviews. Fit vocabulary and Word2Vec only on training data. Keep
negation words. Do not reuse the original Chinese vocabulary or Chinese weights.

## Rock Paper Scissors detection

The active [YOLO11n notebook](../02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) uses the original `Rock-Paper-Scissors.zip` with JPG images and VOC XML. The 6,455 original pairs are **not the training set size**. After filtering, clipping boxes and grouping by image source, there are **3,127 training / 413 validation / 399 test** images.

Follow the [preparation steps](../02-cv-object-detection/data/README.md): **original VOC → grouped COCO → Ultralytics YOLO**. The course reads `02-cv-object-detection/data/rock-paper-scissors-ultralytics/data.yaml` with **0=Rock, 1=Paper, 2=Scissors**. Do not treat the original archive as cleared for redistribution.

**Do not substitute the historical export.** The archived Roboflow v1 YOLO26 gesture archive uses **0=paper, 1=rock, 2=scissors**. See the [module data page](../02-cv-object-detection/data/README.md) for its record. Vehicle counting is a separate YOLO26 lesson. Prepare it as described below.

## Vehicle Counting (Traffic Flow)

The vehicle-counting lesson in both languages uses
[vehicle-counting-rtvul / vehicle-counting-tksu5 v4](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4),
an official YOLO26 export (CC BY 4.0) with 6,565 square 640x640 images in 5 classes.
Source splits are kept: 4,708 train / 1,661 valid / 196 test images and 52,668 / 18,810 / 2,120
boxes. Class IDs keep their original order with lower-cased names (the source listed `Truck`
capitalized): 0=truck, 1=bicycle, 2=bus, 3=car, 4=motorcycle. English and Chinese read the
same import and write their own `outputs/`; both share the locked detection dependency set, which
pins `lapx` so ByteTrack has the `lap` module.

Roboflow exports belong to an account: use the browser download, or call the export REST
endpoint with a personal API key. Both commands are in
`02-cv-object-detection/data/README.md`; keep the key outside the repository. Datasets live
outside the repository in a DataSet staging folder (classroom mirror
`/workspace/DataSet/yolo/`); the importer copies the ZIP, verifies it, and records
provenance. From the repository root:

```powershell
uv run python .\english\scripts\import_vehicle_counting.py --from-staging
```

On macOS/Linux the root uv environment is enough (`uv sync` first), after staging the archive
first (`--staging <dir>` moves the DataSet folder):

```bash
cp "/path/to/vehicle counting.v4i.yolo26.zip" /workspace/DataSet/yolo/
uv run python english/scripts/import_vehicle_counting.py --from-staging
```

or point at any archive with `--archive /path/to/vehicle counting.v4i.yolo26.zip`, or at an
already unpacked export with `--export-dir`. The importer verifies embedded workspace/project
version metadata (`vehicle-counting-rtvul` / `vehicle-counting-tksu5` / 4), the exact class
set, split independence, cross-split duplicates, and box geometry, then writes
`02-cv-object-detection/data/vehicle-counting-tksu5-v4/` with `provenance.json`; the classroom
archive SHA-256 is `3945432ed7ce76c9af3b83db7f0ee68ad898b0996bd7577f88a3b6ee6f0cea20`.
Existing destinations are refused. Three label lines in the source package were segmentation
polygons; the importer rewrites each to its enclosing detection box and records the count.

The lesson's default traffic clip is synthesized offline by
`scripts/build_traffic_demo_video.py` from real annotated vehicle crops, so every spawned
vehicle crosses the counting line exactly once and the counter has a ground truth;
`TRAFFIC_VIDEO=<path.mp4>` switches the same pipeline to a real road video.

## Optional pretrained English model

[DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
provides English positive/negative inference. It has a trained classification head.
Its task and data differ from the LSTM IMDb experiment; model-card metrics are not local results.

## Offline teaching

Run downloads and notebook checks before class, then copy the entire english/ course
with the needed data and weights to an ASCII-named path. Keep separate environment setup
instructions per operating system; virtual environments are not portable. Retain upstream
dataset attribution and terms. Prepared caches are local assets, not committed source files.

