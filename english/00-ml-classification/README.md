# Machine learning · Classification

English course · derived mirror of the Chinese master [`00-ml-classification/`](../../00-ml-classification/README.md) · [English overview](../README.md)

An introductory classical machine-learning lesson. One notebook walks through a complete project on the
same root `.venv` kernel the other lessons use: data preparation, EDA, preprocessing and feature
engineering, six classical classifiers plus XGBoost/LightGBM, GridSearchCV tuning, pickle/joblib/ONNX
model export, and a reusable Pipeline workflow.

**Application: predict a category from a table.** Use passenger records for a historical survival classification exercise. Accuracy needs real labels; this is not a model for real-world safety decisions.

First lab? [Read one example and learn how to read the charts](../../docs/first-lesson.md).

## From training to predictions

On your first pass, follow the SVM through Chapters 1–6: predict with the defaults in 3.8, predict with the tuned model in 4.5, and compare a passenger and the full holdout in 4.6. Then package and reload the complete pipeline once with joblib. The other classifiers, advanced pipelines, pickle, ONNX and boosted trees in Chapter 7 are optional.

1. Inspect survival labels and missing values. Hold out a test split and record the input columns, order and encoding.
2. Fit classifiers on the training split and compare cross-validation scores. Fit preprocessing within each training fold as shown in the Pipeline section.
3. Select settings using validation scores. Read the held-out confusion matrix by true class in rows and predicted class in columns.
4. Save and reload the pipeline. Predict on unlabeled rows and verify their count and PassengerId order. Survived is 0 for a death and 1 for a survivor. Compare ONNX predictions with the original model.

## Three questions for your first classification project

1. **What is the answer column?** `Survived` is the true label, not an input feature. The model can use age, cabin class and port of embarkation. The passenger ID only connects the output back to the original row.
2. **Where does each score come from?** Train on the training split, choose settings by cross-validation, and check the result on a separate holdout split. The holdout has answers. The unlabeled submission file does not, so it cannot tell you the accuracy.
3. **Does correcting one prediction justify swapping models?** In Section 4.6, read the example first. Then count the corrections and new errors across the holdout set. One good example explains a change, but does not prove a better model.

## Start with the notebook

[01 Titanic survival prediction](notebooks/01_Titanic-Case.ipynb) is a binary classification case. The notebook preserves expected outputs from a recorded run, including metrics and figures in `assets/`.

- [Dataset setup](data/README.md) · [Run artifacts](outputs/README.md) · [Reference figures](assets/README.md)

## Run

Run the commands from the repository root, or open the notebook with the PowerShell launcher.

```bash
uv run python english/scripts/execute_and_save.py --group ml --language en
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

```powershell
./start-notebooks.ps1 -Language en -Module ml
```

## Editing

Do not hand-edit this mirror. Edit the Chinese master
[`00-ml-classification/notebooks/01_Titanic-Case.ipynb`](../../00-ml-classification/notebooks/01_Titanic-Case.ipynb),
then regenerate this side:

```bash
uv run python scripts/build_english_course.py --force   # Chinese master -> English mirror
uv run python english/scripts/execute_and_save.py --group ml --language en
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

`scripts/titanic_en.py` holds the English translation tables and is keyed on exact Chinese source text, so a
master edit that is not mirrored there fails the build instead of leaving stale English prose.
