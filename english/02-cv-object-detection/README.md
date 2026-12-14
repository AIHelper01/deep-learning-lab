# Object detection with YOLO26

[Chinese course](../../02-cv-object-detection/README.md) · [Project](../README.md)

## Start with the notebooks

Both main lessons are in [notebooks/](notebooks/). The Chinese and English editions share the same experiments and read-only datasets. Work through them in order.

| Notebook | Task | What it adds |
| --- | --- | --- |
| [01 Rock-paper-scissors detection](notebooks/01-yolo26-rock-paper-scissors.ipynb) | Detect rock, paper, and scissors with YOLO26n | Covers data preparation, training, test evaluation, and single-image prediction |
| [02 Vehicle counting](notebooks/02-yolo26-vehicle-counting.ipynb) | Detect five vehicle classes, track vehicles, and count line crossings | Builds on image detection and counting with tracking across video frames |

Both notebooks include expected outputs and figures from recorded runs. They remain visible after clearing Jupyter outputs.

## Run

Both languages share one dependency set and one read-only dataset, pinned by `pyproject.toml` + `uv.lock`
in the repository root (`uv sync` once covers both, and the notebooks' kernel is the root `.venv`). Import the official archives once from the repository root; importers refuse to
overwrite an existing destination. The [Rock-Paper-Scissors v1 YOLO26 export](https://universe.roboflow.com/melikeavan/rock-paper-scissors-ishcs/dataset/1) contains 3,939 training, 338 validation, and 186 test images. The class IDs are `0=paper, 1=rock, 2=scissors`. See the [data guide](data/README.md) for setup details.

```bash
uv run python english/scripts/fetch_rps.py \
  --archive /workspace/DataSet/yolo/Rock-Paper-Scissors.v1i.yolo26.zip --class-names paper rock scissors
uv run python english/scripts/import_vehicle_counting.py --from-staging
```

Windows: `uv sync --locked --default-index https://pypi.org/simple` in the repository root, then
`.\start-notebooks.ps1 -Language en -Module detection` and
`uv run python .\english\scripts\fetch_rps.py --archive C:/Users/will/Downloads/Rock-Paper-Scissors.v1i.yolo26.zip --class-names paper rock scissors`.

Data is read-only and shared: `data/rock-paper-scissors-ishcs-v1/` and `data/vehicle-counting-tksu5-v4/`. Each
language keeps its own runs: English in this module's `outputs/`, Chinese in
`../../02-cv-object-detection/outputs/`. The importer preserves splits and annotations and records source, ZIP SHA-256,
class mapping and counts in `provenance.json`.

Classroom defaults are ten epochs at 320 pixels for the gesture experiment and five epochs at 320 pixels for vehicle
counting (its dataset is an order of magnitude larger). Set `COURSE_EPOCHS=1` for one real full-dataset epoch with
held-out evaluation; `COURSE_SMOKE=1` instead uses COCO8 and is neither a gesture nor a counting experiment. Record
the actual run mode alongside every metric. The saved runs come from an Apple Silicon Mac on MPS; NVIDIA CUDA
has not been validated. Ultralytics turns on warn-only determinism with `seed=42`, but the MPS autograd kernel
`index_put_with_accumulate_mps` has no deterministic implementation, so a rerun matches the recorded metrics in
aggregate rather than bit for bit.

Expected-output text comes from the saved runs. Figures are stored in `assets/`.
After a new run, refresh both from the repository root with
`uv run python scripts/embed_expected_outputs.py --module 02-cv-object-detection`.

## Vehicle counting notebook

[Vehicle counting notebook](notebooks/02-yolo26-vehicle-counting.ipynb) works on the
[vehicle-counting v4 dataset](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4)
(CC BY 4.0, five vehicle classes) and goes from detection counting to traffic flow with tracking plus line crossings.
It reuses the locked detection dependency set (plus the `lapx` tracking dependency), stores data in
`data/vehicle-counting-tksu5-v4/`, and keeps its runs in this module's `outputs/`. The full executed evidence -
per-cell expected outputs, per-epoch validation metrics, test-split metrics and the tracking result - is written up in
the [vehicle counting run report](lessons/05-vehicle-counting-run-report.md). See
[dataset provenance](../docs/datasets.md#vehicle-counting-traffic-flow) for import, splits, and the three normalized
segmentation label lines. The mirrored Chinese notebook is
[here](../../02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb).

The default traffic clip is synthesized offline from real vehicle crops in the dataset, so every crossing has a known
answer; set `TRAFFIC_VIDEO=/path/to/your.mp4` to count a real video instead. The counting and line-crossing
implementation lives in [common/traffic_counting.py](../common/traffic_counting.py).

Set `VEHICLE_CHECKPOINT` to a trained `best.pt` to skip training, keeping `args.yaml` in the same run folder. COCO8 smoke mode skips the vehicle video. In the [recorded replay](../reports/vehicle-counting-v2-executed.json), the synthetic clip total was correct (six vehicles), but the direction split was wrong: 5 forward and 1 backward versus 4 and 2.

## Supporting lessons and dataset formats

- [Computer vision overview](lessons/01-cv-overview.md) · [CNN foundations](lessons/02-cnn-basics.md)
- [Detection and YOLO26](lessons/03-yolo-theory.md) · [Practical experiment checklist](lessons/04-yolo-practice.md)
- [Vehicle counting run report](lessons/05-vehicle-counting-run-report.md)

[VOC / COCO / YOLO conversion and Xiaotudui Labs inspection](dataset-formats/README.md) form a separate
topic; training reads YOLO directly. Sources, licences, hashes and splits live in the
[dataset guide](../docs/datasets.md), executed numbers in [reports/](../reports/README.md).

## Historical comparisons

The historical mirror-trained [notebook](archive/01-yolo26-rps-legacy-executed.ipynb) is retained for comparison; its
metrics do not describe the current dataset. The superseded Chinese PaddleYOLO/YOLO11 lesson stays in place at
[the Chinese notebook path](../../02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb) as read-only history (never executed, no
English twin), and its old lecture notes are archived under `archive/lessons/`; see
[archive/README.md](archive/README.md).
