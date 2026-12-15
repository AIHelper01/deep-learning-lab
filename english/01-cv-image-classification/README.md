# Image classification

[Chinese course](../../01-cv-image-classification/README.md) · [Project](../README.md)

**Application: give the whole image one label.** A handwritten digit resembles one form field; a color photo resembles an image to sort. If you also need the location of each object, use detection instead.

First lab? [Read one example and learn how to read the charts](../../docs/first-lesson.md).

## Choose a notebook

All four main lessons are in [notebooks/](notebooks/). Work through them in order. Each includes expected outputs from a recorded run that stay visible after clearing Jupyter outputs.

| Notebook | Data and model | What it adds |
| --- | --- | --- |
| [01 LeNet on MNIST](notebooks/01-lenet-mnist.ipynb) | Grayscale handwritten digits, LeNet trained from scratch | Introduces the full workflow from data preparation to checkpoint evaluation and single-image prediction |
| [02 LeNet on CIFAR-10](notebooks/02-lenet-cifar10.ipynb) | RGB object images, LeNet trained from scratch | Reuses the LeNet workflow with three-channel inputs and a different set of classes |
| [03 ResNet18 on CIFAR-10](notebooks/03-resnet-cifar10.ipynb) | Same dataset as lesson 02, ResNet18 | Freezes the pretrained backbone and trains the classification head to contrast transfer learning with training from scratch |
| [04 LeNet with custom image folders](notebooks/04-lenet-custom-data.ipynb) | MNIST exported into class folders, LeNet trained from scratch | Uses ImageFolder to load a custom directory layout, verify class indices, and write dataset indexes |

## Standalone demo

[05 Image Classification Training Studio · MNIST](notebooks/05-image-classification-studio.ipynb)
runs from a fresh kernel. It shows LeNet batch progress, a dark dashboard, and the best validation
epoch. It runs the full training and inference workflow by default. Set `COURSE_DASHBOARD_TRAINING=1`
before starting the kernel to continue from a copy of the best checkpoint and save separate weights
to `dashboard_best_model.pt`.

## Project workflow

| Stage | What to run and verify |
| --- | --- |
| Prepare and inspect data | Fix the random seed. Review split sizes and example images. Lessons 01–03 and 05 use classroom subsets. Lesson 04 exports MNIST class folders and three CSV indexes. |
| Train and monitor | Check input and logit shapes. Record loss and accuracy each epoch. Compare the training and validation curves and look for divergence. |
| Select, save, and reload | Save `best_model.pt` by validation accuracy and reload it for testing. Create a fresh model on the selected device for inference and save `inference_settings.json`. Keep the architecture, image size, normalization, and class order with the weights. |
| Evaluate and inspect errors | Section 8 starts with correct and incorrect counts. Read each row of the confusion matrix from the true class to its predictions. Green marks correct counts, red marks errors, and blanks mean zero. Recall appears on the right. Compare per-class metrics, the five most frequent error pairs and up to six high-confidence mistakes. Test changes on validation data. |
| Predict one image | Export and read `sample_input.png` by default. Verify that the file preprocesses to the same test tensor. Change `IMAGE_PATH` to use your own file. The original image and ten class probabilities appear side by side in `single_prediction.png`. |
| Predict a folder | Run six test images by default. Change `IMAGE_DIR` to use your own directory. The notebook sorts filenames, processes mini-batches, and writes filenames, predictions, and scores to `batch_predictions.csv`. Each page shows up to six images with true labels, predictions and confidence. Red text and borders flag errors. Map filenames to class names in `LABELS_BY_FILE` for your own images. Missing labels appear as unknown. Pages are saved as `batch_predictions_01.png` and so on. |

Each language writes to its own `outputs/<experiment>/` directory. Reruns replace artifacts with
the same names. Copy the output directory first if you want to keep several runs for comparison.
Confidence is the model softmax score. Use labeled test data to measure accuracy. The three-epoch
classroom runs illustrate the project workflow. Full-dataset and out-of-domain performance require separate evaluation.

## How to read the curves and mistakes

Start with one image and its label. A **batch** is a small group of images the model takes in at once. An **epoch** is roughly one pass through the training set. Falling training loss means the model is fitting the training data. If validation performance stops improving or gets worse, the model may be memorising those examples.

In the confusion matrix, **start with the row for the true class**. For a real 7 predicted as 1, look for row 7, column 1, then inspect a matching image. Even a high-confidence prediction can be wrong: look at the strokes or background, not just the score. Without labels on your own images, you can report predictions and confidence, but not accuracy.

## Classroom route: see when the old setup stops being enough

Start with 01 to train, select a checkpoint, read errors and predict one image. In 02, LeNet provides a baseline on the more complex CIFAR-10 task (**37.10%**). In 03, the same CIFAR-10 split and holdout examples reach **83.60%** with a pretrained ResNet18 setup. Input size, preprocessing and training strategy also change, so the gain does not isolate architecture alone. Use 04 for folder labels and 05 to observe training.

All five lessons compare logits after checkpoint reload. Smoke runs write to a separate experiment directory ending in `-smoke`. Lesson 04 also checks the paths and labels actually read by ImageFolder against the export manifest and stops on missing or extra files.

## Relationship to the Chinese course

The repository rule is that the Chinese lessons are the masters and this side is the derived mirror
(see [AGENTS.md](../../AGENTS.md)). The tables in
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
- `outputs/<experiment>/`: weights, curves, confusion matrices, `metrics.json` (training history and evaluation), inference settings, and batch predictions.
- `confusion_matrix.png`, `top_errors.png`, `high_confidence_errors.png` are saved in the experiment folder. The two error plots are generated only when errors occur.

Data and experiment products stay out of Git.

## Run

Open a notebook and run it top to bottom, or execute a whole lesson and keep its real output:

```bash
# From the repository root
uv sync --locked
uv run --locked python english/scripts/execute_and_save.py --group vision
uv run --locked python scripts/embed_expected_outputs.py --module 01-cv-image-classification
# To run only the standalone demo, append --notebook 05-image-classification-studio to the execution command.
```

[Measured results](../reports/README.md#image-classification-project-run-2026-12-10) · [Environment setup](../docs/environment-setup.md) · [Data and provenance](../docs/datasets.md)
