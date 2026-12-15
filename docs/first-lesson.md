
# Your first lab

[English course overview](../english/README.md) · [Learning paths](learning-path.md) · [中文](first-lesson.zh-CN.md)

![Read one example, run the default, check the result, then change one thing](../english/docs/assets/first-lesson-en-1.svg)

**Start with [Auto MPG regression](../english/00-ml-regression/notebooks/01_Auto-MPG-Regression.ipynb).** Read the weight and actual MPG of one car, then fit the weight-only line. If you can point to where you would read the prediction for a 4,000 lb car, the first step is done. Compare errors when you reach SVR; you do not need to memorize its three settings up front.

- **Just read:** Open the notebooks and look at the saved figures, tables and expected outputs. No installation needed. The numbers record a course run; they are not a promise of identical results on every machine.
- **Run along:** [Set up the environment](environment-setup.md) and [find the right dataset](datasets.md). Run cells from top to bottom. If you restarted the kernel, run earlier cells again before continuing.
- **Try your own data:** Run the default example first. Change only one thing and write down how you compared it. You can show predictions on unlabeled inputs, but you cannot report accuracy on them.

## Give each dataset a job

![Training, validation, held-out testing and unlabeled predictions have different jobs](../english/docs/assets/data-roles-en-1.svg)

**Cross-validation** rotates smaller training and validation portions within the training side; it does not reuse the final holdout. Filling missing values, scaling numbers and building a vocabulary are learned steps, too. Fit those rules on the current training portion and apply them to validation or test data without fitting again.

## What to look at first

| Case | Start here | Easy mistake to avoid |
| --- | --- | --- |
| [Auto MPG](../english/00-ml-regression/README.md) | Read the gap between actual and predicted values. For example, 25 and 27 differ by 2 MPG. | MAE is in MPG, not percent. Here residual means actual minus predicted, so a positive value means the model guessed low. |
| [Titanic](../english/00-ml-classification/README.md) | Read the confusion matrix: rows are actual, columns are predicted. | That matrix uses out-of-fold training predictions. Holdout accuracy is a separate result. |
| [Image classification](../english/01-cv-image-classification/README.md) | See whether the training and validation curves separate. Then inspect a confident mistake. | Moving from MNIST to CIFAR-10 changes more than color. Also check whether LeNet and ResNet start from the same pretraining conditions. |
| [Gesture detection](../english/02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) | Compare the actual and predicted boxes on one image: is the class right, and is the box in the right place? | Confidence is not box accuracy. One image does not replace test-set mAP. |
| [Vehicle counting](../english/02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb) | Follow a vehicle ID across frames and see where and in which direction it crosses. | Correct totals can hide direction errors: 4/2 and 5/1 both total 6. |
| [Sentiment](../english/03-nlp-sentiment-analysis/README.md) | Compare “good” with “not good” and see if the prediction changes. | Splitting words is not understanding. Example sentences can expose mistakes, but cannot replace a holdout score. |

**Finish by filling in this sentence:** “I gave the model ___ and it returned ___; I checked it using ___ and found this mistake: ___.”
