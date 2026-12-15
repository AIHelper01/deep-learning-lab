# 先把预测样本隔开，只去掉无标签表的答案，不改变车辆的原始编号。
"""Create the two offline Auto MPG classroom files from the original Kaggle CSV."""

import argparse
from pathlib import Path

import pandas as pd


def classroom_files(data_dir: Path) -> dict[str, str]:
    cars = pd.read_csv(data_dir / "auto-mpg.csv", keep_default_na=False)
    cars.columns = cars.columns.str.replace(" ", "_")
    cars.index.name = "row_id"
    assert len(cars) == 398 and pd.to_numeric(cars["mpg"], errors="coerce").notna().all()
    names = cars["car_name"].str.strip().str.casefold()
    # A singleton name can be held out without separating two records for the same name.
    singleton = cars.loc[~names.duplicated(keep=False)]
    selected = singleton.sample(n=5, random_state=42).sort_index()
    labeled = cars.drop(index=selected.index)
    unlabeled = selected.drop(columns="mpg")
    assert len(labeled) == 393 and len(unlabeled) == 5
    assert set(names.loc[labeled.index]).isdisjoint(names.loc[unlabeled.index])
    return {"LabeledData.csv": labeled.to_csv(lineterminator="\n"), "UnlabeledData.csv": unlabeled.to_csv(lineterminator="\n")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "00-ml-regression" / "data"
    parser.add_argument("--data-dir", type=Path, default=default)
    parser.add_argument("--check", action="store_true", help="Verify the saved split without writing.")
    args = parser.parse_args()
    for filename, content in classroom_files(args.data_dir).items():
        path = args.data_dir / filename
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Dataset split differs: {path}")
        else:
            path.write_bytes(content.encode("utf-8"))
        print(f"{'Checked' if args.check else 'Wrote'} {filename}")


if __name__ == "__main__":
    main()
