# Deep Learning Lab — English Training Edition

[Project overview](../README.md) · [Chinese course](../README.zh-CN.md)

Start with a notebook in any of the four modules. The 14 current English notebooks match the Chinese course cell by cell and place recorded expected outputs and figures at the corresponding steps.

| Module | Notebook entry | Learning path |
| --- | --- | --- |
| 00 Machine learning · Classification | [Titanic survival prediction](00-ml-classification/README.md#start-with-the-notebook) | Explore data, compare classifiers, tune models, and export a pipeline |
| 01 Image classification | [Image classification notebooks](01-cv-image-classification/README.md#choose-a-notebook) | MNIST, CIFAR-10, transfer learning, and custom image folders |
| 02 Object detection | [Object detection notebooks](02-cv-object-detection/README.md#start-with-the-notebooks) | YOLO26 rock-paper-scissors detection and vehicle tracking with line-crossing counts |
| 03 Sentiment analysis | [Sentiment analysis notebooks](03-nlp-sentiment-analysis/README.md#start-with-the-notebooks) | IMDb reviews, word embeddings, and LSTM in PyTorch or PaddlePaddle, followed by optional pretrained inference |

## Start a class

From the repository root, run `./start-notebooks.ps1 -Language en -Module vision`, or use the
English shim `./english/start-notebooks.ps1`. Select `ml`, `detection`, `pytorch`, or `paddle` for
another module. See [environment setup](docs/environment-setup.md) and the [dataset guide](docs/datasets.md).

All authored explanations, code comments, class labels, charts, and messages are English.
Saved output charts and predictions come from English-side runs. The Titanic module shares three optional reference screenshots with the Chinese edition. Image classification and sentiment analysis keep separate data processing and caches by language. Current English/Chinese detection deliberately shares
its official v1 dataset and locked environment; checkpoints and logs stay separate by language. Third-party system errors may still
follow the operating system's language; use an English OS/kernel locale for a fully English UI.

See the [adaptation map](docs/adaptation-map.md) for every original case and its English counterpart.

The notebooks retain locally executed outputs, including charts and predictions.
Use the uv launcher in [environment setup](docs/environment-setup.md). Current detection
runs on Python 3.12.12, PyTorch 2.14.1, and Ultralytics 8.4.177, and every other lesson now
runs in the same repository root `.venv` on those locked versions. Classification and NLP
saved outputs use their documented classroom parameters. Detection now uses the official melikeavan RPS v1 YOLO26 export:
3,939 training, 338 validation, and 186 test images. The delivered English lesson ran the
default ten epochs on Apple Silicon MPS in 1445.70 seconds on 2026-12-08, in the repository
root's own `.venv`, and reached test mAP50 0.9537 and mAP50-95 0.7601 with its single-image
prediction `paper` at 0.897 - the same numbers the Chinese edition reported. The vehicle-counting
lesson ran five epochs on the official vehicle-counting v4 export in 1144.93 seconds and reached
test precision 0.8024, recall 0.6242, mAP50 0.7017 and mAP50-95 0.4012, again identical to the
Chinese edition, with a line-crossing total and class attribution that matched the clip's ground truth. Previous
mirror-trained outputs are archived.
See [execution reports](reports/README.md) for the scope and current Chinese run.
The recorded detection runs used MPS. The PaddlePaddle route uses CUDA when available and CPU on Apple Silicon. Dataset conversion and Xiaotudui Labs inspection
are a [separate topic](02-cv-object-detection/dataset-formats/README.md).
