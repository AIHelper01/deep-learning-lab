# Auto MPG data

Both editions use the [shared Kaggle CSV](../../../00-ml-regression/data/auto-mpg.csv) without modifying it. All 398 rows agree with the revised UCI data: eight numeric fields match, and car names match after trimming and case-folding. The six missing horsepower values are parsed as missing at runtime.


The shared split includes [393 labeled rows](../../../00-ml-regression/data/LabeledData.csv) with MPG and [five unlabeled rows](../../../00-ml-regression/data/UnlabeledData.csv) without it. The script chooses five singleton car names with fixed seed 42 so there is no overlap by name. Both files carry the original row IDs; training and holdout error use only the labeled file. Verify the split with `uv run python scripts/prepare_auto_mpg.py --check`.

[Kaggle Auto MPG](https://www.kaggle.com/datasets/uciml/autompg-dataset) · [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto-mpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5859H](https://doi.org/10.24432/C5859H).

SHA-256: `09a282cf12c7ab4ffb517b496b0dd1a8bac6e95977178cc7832c32044c32c3f6`
