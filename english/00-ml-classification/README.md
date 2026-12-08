# Machine learning · Classification

English course · derived mirror of the Chinese master [`00-ml-classification/`](../../00-ml-classification/README.md) · [English overview](../README.md)

An introductory classical machine-learning lesson. One notebook walks through a complete project on the
same root `.venv` kernel the other lessons use: data preparation, EDA, preprocessing and feature
engineering, six classical classifiers plus XGBoost/LightGBM, GridSearchCV tuning, pickle/joblib/ONNX
model export, and a reusable Pipeline workflow.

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
