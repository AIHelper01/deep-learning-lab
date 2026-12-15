# Learning Paths

[English use cases](../english/README.md) · [中文](learning-path.zh-CN.md)

**Never run a notebook?** Start with [Your first lab](first-lesson.md).

![Four steps for your first experiment](../english/docs/assets/first-lesson-en-1.svg)

| I want to learn | Suggested route |
| --- | --- |
| Make predictions from tables | [Auto MPG regression](../english/00-ml-regression/README.md) → [Titanic classification](../english/00-ml-classification/README.md). Both 00 lessons stand alone. Starting with regression makes the difference between error size and a wrong label easier to see. |
| Use images and video | [MNIST digits](../english/01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) → [Color images and transfer learning](../english/01-cv-image-classification/README.md) → [YOLO11n gestures](../english/02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) → [YOLO26 vehicle crossings](../english/02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb). Recognize a category, locate objects, then count events across frames. |
| Read sentiment from text | [Tokenization](../english/03-nlp-sentiment-analysis/notebooks/01-nlp-overview.ipynb) → [Word vectors](../english/03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb) → [LSTM contextual encoding](../english/03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb). The PyTorch route does not require vision first. |

## When is an experiment complete?

Explain the input, output and ground truth. Keep training, model selection and final evaluation data separate. Pick a metric that matches the task and inspect one failure. If the lesson saves a model or pipeline, reload it and verify a prediction. Say what stayed fixed and what changed in any comparison. Unlabeled inputs can produce predictions, not an accuracy score.

[Annotation formats and visual inspection](../english/02-cv-object-detection/dataset-formats/README.md) can be studied on its own. For custom image folders, the training dashboard or a pretrained sentiment model, use the optional paths in the module guides.
