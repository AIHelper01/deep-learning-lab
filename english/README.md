# Deep Learning Lab: English AI Practice Cases

[Project overview](../README.md) · [Chinese course](../README.zh-CN.md)

Start with a question: **Do you need a number, a category, a location, or a count of events over time?** Each case explains what to put into the model, what comes out, and how to check the result.

**New here?** Start with [Your first lab](../docs/first-lesson.md) to see how to run one example and read its results.

## Six hands-on scenarios

| Scenario | Input → output | What to check | Open |
| --- | --- | --- | --- |
| Predict a number from a table: vehicle fuel economy | Weight, horsepower, model year and other attributes → miles per gallon (MPG) | Read MAE in MPG and inspect residuals. Historical training data do not establish performance on modern cars. | [Notebook](00-ml-regression/notebooks/01_Auto-MPG-Regression.ipynb) · [Guide](00-ml-regression/README.md) |
| Predict a category from a table: Titanic | Passenger attributes such as age, class and fare → survived or not | Read holdout accuracy and the out-of-fold confusion matrix from the training data. Unlabeled passengers get predictions, not an accuracy score. | [Notebook](00-ml-classification/notebooks/01_Titanic-Case.ipynb) · [Guide](00-ml-classification/README.md) |
| Recognize an image category: digits and color objects | One image → one digit or object class | Read the confusion matrix and inspect errors. MNIST is single-digit recognition, not full-form OCR. | [Notebook](01-cv-image-classification/notebooks/01-lenet-mnist.ipynb) · [Guide](01-cv-image-classification/README.md) |
| Locate an object: rock, paper, scissors | One image → zero or more gesture boxes with classes and scores | Check location and class separately. Use holdout mAP, not three photos, for the overall score. | [Notebook](02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) · [Guide](02-cv-object-detection/README.md) |
| Count events in a video: vehicle crossings | Video and a counting line → crossing counts by direction and vehicle class | Check direction and class, not only the total. A labeled synthetic clip is not a road test. | [Notebook](02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb) · [Guide](02-cv-object-detection/README.md) |
| Read the tone of a review: sentiment classification | One review → positive or negative, with model scores | Score labeled holdout reviews and inspect negation and contrast errors separately. | [Notebook](03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb) · [Guide](03-nlp-sentiment-analysis/README.md) |

## Where should I start?

- **Tables:** Start with Auto MPG regression to see how far off a numeric prediction is. Then try Titanic classification to see which labels the model confuses. The two 00 cases are independent.
- **Vision:** Run the complete handwritten-digit lesson first. Use the CIFAR-10 lessons to compare a baseline and a transfer-learning setup on color images. Choose detection when you need locations, and video counting when you need events across frames.
- **Text:** Go from tokens to word vectors, then use a bidirectional LSTM to read context. You do not need the vision lessons first. The pretrained sentiment model is an optional inference exercise.

**Teach each lesson in four steps:** name the input and output, inspect one example, run the main workflow and read its results, then try tuning or a new model or dataset. Code comments explain why each step is there.

## How to use the lab

- **Read the results:** Open a notebook and view its saved outputs and figures. No setup is needed to read them.
- **Reproduce a run:** Follow the selected module's data guide. Start from the repository root and use the shared environment.
- **Try your own inputs:** Check whether the labels, units or counting rules still apply. With no ground truth, show predictions only; do not report accuracy.

Start from the repository root in PowerShell. This example opens regression:

```powershell
./start-notebooks.ps1 -Language en -Module regression
```

Other module flags: `ml` (classification), `vision` (image classification), `detection` (gestures and traffic), and `pytorch` (sentiment). The English sentiment lessons use IMDb reviews; the Chinese lessons use ChnSentiCorp. The same workflow does not mean identical data or scores.

[Learning paths](../docs/learning-path.md) · [Environment setup](docs/environment-setup.md) · [Data guide](docs/datasets.md) · [Measured runs](reports/README.md)
