# Image classification

[Chinese course](../../01-cv-image-classification/README.md) · [Project](../README.md)

## Choose a notebook

All four main lessons are in [notebooks/](notebooks/). Work through them in order. Each includes expected outputs from a recorded run that stay visible after clearing Jupyter outputs.

| Notebook | Data and model | What it adds |
| --- | --- | --- |
| [01 LeNet on MNIST](notebooks/01-lenet-mnist.ipynb) | Grayscale handwritten digits, LeNet trained from scratch | Introduces the full workflow from data preparation to checkpoint evaluation and single-image prediction |
| [02 LeNet on CIFAR-10](notebooks/02-lenet-cifar10.ipynb) | RGB object images, LeNet trained from scratch | Reuses the LeNet workflow with three-channel inputs and a different set of classes |
| [03 ResNet18 on CIFAR-10](notebooks/03-resnet-cifar10.ipynb) | Same dataset as lesson 02, ResNet18 | Freezes the pretrained backbone and trains the classification head to contrast transfer learning with training from scratch |
| [04 LeNet with custom image folders](notebooks/04-lenet-custom-data.ipynb) | MNIST exported into class folders, LeNet trained from scratch | Uses ImageFolder to load a custom directory layout, verify class indices, and write dataset indexes |

Each main experiment covers data inspection, model definition, training, checkpoint
selection, evaluation, and inference. The custom-folder experiment also writes CSV indexes.
Outputs are separated by experiment name. Use validation data for model selection; hold
test data back for final evaluation. The default short runs prioritize teaching flow.

All four lessons cover data and EDA, a forward-pass shape check, training and evaluation, error analysis, deployment preparation, and single-image inference. Each appendix includes a dashboard with an optional continued-training run.

## Relationship to the Chinese course

The repository rule is that the Chinese lessons are the masters and this side is the derived mirror
(see `AGENTS.md`): the tables in
`scripts/build_chinese_course.py` (data file `scripts/course_en.py`) key on the Chinese text and
derive these notebooks from the Chinese lessons. Both sides match cell by cell and differ only in narration, console text, plot
labels and class names. Before editing a lesson, read the Migration status section of `AGENTS.md` and
do not regenerate either side from the wrong direction.

The custom-folder lesson exports MNIST into `train/zero`, `train/one`, ... folders; the
original LEDNUM collection has no verified public download, so the lesson teaches folder
indexing and does not claim LED-domain accuracy. Folder names stay ASCII; the Chinese
mirror maps them to Chinese display labels.

## Data and outputs

- `data/MNIST/raw/`: original MNIST (also downloaded automatically on first run).
- `data/cifar10/`: CIFAR-10, downloaded on first run, or copied from the DataSet staging area as
  described in `data/README.md`.
- `data/custom-digits-balanced/`: the `train/<class>` folders the custom-folder lesson exports from
  MNIST; the script creates them.
- `assets/`: figures referenced by the `**Expected output:**` blocks inside the notebooks.
- `outputs/<experiment>/`: weights, curves, confusion matrices and `metrics.json`.

Data and experiment products stay out of Git.

## Run

Open a notebook and run it top to bottom, or execute a whole lesson and keep its real output:

```bash
uv run python english/scripts/execute_and_save.py --group vision
uv run python scripts/embed_expected_outputs.py --module 01-cv-image-classification
```

[Environment setup](../docs/environment-setup.md) · [Data and provenance](../docs/datasets.md)
