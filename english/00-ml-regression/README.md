# 00 Machine learning · Regression

A parallel lesson to [00 Classification](../00-ml-classification/README.md). Classification predicts a category; regression predicts a continuous value. Predict MPG (Miles Per Gallon) from weight first, then add horsepower, model year and other inputs.

[Open the Auto MPG notebook](notebooks/01_Auto-MPG-Regression.ipynb) · [Chinese master](../../00-ml-regression/README.md) · [Source and license](data/README.md)

**Application: predict a number from a table.** Estimate MPG from historical vehicle specifications. Check the average error in MPG, not the percentage of cars guessed exactly.

First lab? [Read one example and learn how to read the charts](../../docs/first-lesson.md).

## From training to prediction

Fit a straight line and read the prediction at 4,000 lb. For the actual project, train a multi-feature RBF-SVR, tune C, epsilon and gamma in grouped folds, compare both models on the holdout, and predict the same five unlabeled cars. Read MAE, RMSE, R² and the residual chart before saving and reloading the full pipeline.


Split the 393 labeled rows in `LabeledData.csv` into training and holdout data. Model selection never sees the holdout. At the end, predict all five rows in `UnlabeledData.csv` and export them without scoring them. The route mirrors the classification lesson: data, features, baseline, tuning and prediction, pipeline, then saving.

## Start with the notebook

Run through Save and reload on your first pass. Leave the optional exercises for later.

The optional lab compares multiple linear regression, Ridge, Lasso, KNN, SVR, a decision tree, a random forest and gradient boosting on the same five training folds. It does not replace the main submission model.

## Run

Use the shared repository-root uv environment. The dataset is included locally, with no Kaggle account needed for execution.

```bash
uv sync --locked
uv run python english/scripts/execute_and_save.py --group regression --language en
uv run python scripts/embed_expected_outputs.py --module 00-ml-regression
```

In PowerShell, use `./start-notebooks.ps1 -Language en -Module regression`. The existing `-Module ml` still opens classification. Artifacts go to this module's `outputs/auto-mpg/`.
