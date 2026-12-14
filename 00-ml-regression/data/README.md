# Auto MPG 数据

[auto-mpg.csv](auto-mpg.csv) 是 Kaggle 下载包中的原始 CSV。逐行核对了 UCI 修订版的 398 行：八个数值字段一致，车名去除两端空白并统一大小写后也一致。保留 6 条马力缺失记录，运行时才解析缺失值，不改原文件。中英文共用这一份数据。


`LabeledData.csv` 有 393 条及真实 MPG；`UnlabeledData.csv` 有 5 条且没有 MPG。准备脚本用固定种子 42 从车名只出现一次的记录中抽 5 条，两份文件无同名车型重合。原 CSV 不改，两个派生文件带原始行号 `row_id`；训练、留出都只用带标签表。可用 `uv run python scripts/prepare_auto_mpg.py --check` 核验拆分。

[Kaggle Auto MPG](https://www.kaggle.com/datasets/uciml/autompg-dataset) · [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto-mpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5859H](https://doi.org/10.24432/C5859H).

SHA-256: `09a282cf12c7ab4ffb517b496b0dd1a8bac6e95977178cc7832c32044c32c3f6`
