# Execution evidence

Every number here comes from a real Jupyter kernel run with outputs saved into the notebook, and every number is
labelled with its run mode. Three environments produced the evidence:

- **Most recent:** the course's own environment - the repository root uv project's `.venv` (`uv sync --locked`),
  Python 3.12.12 on an Apple Silicon Mac (MPS for PyTorch and Ultralytics, CPU for Paddle and scikit-learn). On
  2026-12-08 it re-executed all 14 current lesson notebooks on both language sides with the default classroom
  parameters; every `*-executed.json` row it produced records `"executable": ".../deep-learning-lab/.venv/bin/python3"`.
- **Earlier:** the retired classroom environment outside the repository, `~/env_dl_uv`, which produced the same
  lessons on 2026-10-18 on the same locked versions. The ml/vision/NLP numbers reproduced from it are identical;
  the MPS detection runs differ slightly, as documented below.
- **Earliest:** four per-module uv environments on a Windows machine, which produced some English
  image-classification and NLP evidence (their reports record `E:\...` executables).

MPS is verified on that machine; CUDA is unverified everywhere. `data/` and `outputs/` are excluded from Git, so the
datasets must be staged in the DataSet folder and then copied in before a run (see the module `data/README.md` files,
which give both the `cp` command and the download command, and the [dataset guide](../docs/datasets.md)).

## Vehicle checkpoint replay and direction audit

The [vehicle replay report](vehicle-counting-v2-executed.json) records the reloaded checkpoint, paired validation count errors, and the synthetic direction check. Total crossings matched, but the direction split did not. These results are separate from the original training run below.

## Vehicle counting, traffic flow (2026-12-08, MPS)

Both language courses ran the full lesson on the official
[vehicle-counting-tksu5 v4](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4)
export with the classroom defaults (YOLO26n, 5 epochs at `imgsz=320`, `seed=42`), then evaluated the 196-image test
split and counted vehicles in images and in a tracked video, both in the repository root `.venv` on MPS.

| Course | Notebook | Seconds | Code cells | Outputs | Figures |
|---|---|---:|---:|---:|---:|
| English | `notebooks/02-yolo26-vehicle-counting.ipynb` | 1144.93 | 13 | 19 | 7 |
| Chinese | `../../02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb` | 1142.70 | 13 | 19 | 7 |

This time the two languages agree exactly on every metric. Validation mAP50 per epoch 0.4786, 0.5485, 0.6337, 0.6482,
0.6599 (cumulative 229/449/666/881/1096 s in the English run and 226/437/648/864/1086 s in the Chinese run); test
precision 0.8024, recall 0.6242, mAP50 0.7017, mAP50-95 0.4012 in both. The image-counting error is dominated by one
dense image: zero-shot 4.33 vehicles per image over six test images and 3.75 over the four images also used for the
fair comparison, against 4.25 for the fine-tuned weights on those same four images - 13 of those 17 absolute errors
come from a single image holding 13 motorcycles that none of the weights detect at 320 pixels. Line-crossing tracking
on the generated clip: 5 forward, 1 backward, 6 unique vehicles out of 13 tracks, 40.0 vehicles per minute against 6
ground-truth crossings - a deviation of exactly 0, and every class was attributed correctly, so the spawned `car` was
no longer folded into `bus` as it was in October; the direction split was 5 forward/1 backward against a ground truth of
4 forward/2 backward. The Chinese numbers are recorded in
[the Chinese narrative report](../../02-cv-object-detection/lessons/05-vehicle-counting-run-report.md).

- Narrative report with every quoted output and figure: [English course](../02-cv-object-detection/lessons/05-vehicle-counting-run-report.md),
  [Chinese course](../../02-cv-object-detection/lessons/05-vehicle-counting-run-report.md).
- [English execution](detection-executed.json), [Chinese execution](detection-zh-CN-executed.json).
- Run folders (`runs/vehicle-counting-v4-yolo26n-*`) hold weights, curves, confusion matrices and `metrics.json`.
- Five epochs at 320 pixels did not converge: validation mAP50 was still rising. These are the numbers of *this*
  classroom run, not the ceiling of the dataset. Raising `imgsz` and `epochs` is the first lever.
- The tracking ids are the least stable part: the same clip produced 10 tracks in the 2026-10-18 run and 13 now, for
  six real vehicles, and that run's test metrics were 0.7308 / 0.6983 / 0.4071 against 0.8024 / 0.7017 / 0.4012 here.
  MPS reductions have no deterministic kernel, so quote one run rather than blending runs.

## Rock-paper-scissors detection

Both courses ran the delivered lesson on 2026-12-08 with its classroom defaults - YOLO26n, **ten epochs** at
`imgsz=320`, `batch=8`, `seed=42` - on Apple silicon MPS in the repository root `.venv`, over all 3,939 training
images.

| Course | Seconds | test mAP50 | test mAP50-95 |
|---|---:|---:|---:|
| English | 1445.70 | **0.9537** | **0.7601** |
| Chinese | 1426.10 | **0.9537** | **0.7601** |

Same data, same seed, same defaults, so the two languages agree; the single-image test prediction is `paper` at
0.897 confidence in both. Rows live in [detection-executed.json](detection-executed.json) and
[detection-zh-CN-executed.json](detection-zh-CN-executed.json).
- [Run summary and checkpoints](rps-v1-run-summary.json), [source verification](rps-v1-data-checks.json),
  [class review](rps-v1-class-id-review.png), [runtime environment](rps-v1-environment.json),
  [installed packages](uv-detection-v1-environment.txt).
- Each notebook keeps four figures: epoch metrics, test confusion matrix, test predictions, single-image prediction.
- MPS reaches the Ultralytics determinism switch, whose `index_put_with_accumulate_mps` kernel has no deterministic
  implementation. The two languages matched to four decimals here (0.9537 / 0.7601), but the same lesson measured
  0.9410 / 0.7467 in the 2026-10-18 run: a rerun matches in aggregate, not bit-for-bit.
- [Format conversion validation](dataset-formats-validation.json): 186 images, 204 boxes, exact
  image-byte preservation, box round trips within 0.001 pixel tolerance.
- The earlier mirror execution is `detection-legacy-executed.json` and its notebook is in
  `02-cv-object-detection/archive/`. Its 0.904/0.524 metrics belong to a different dataset package and must never be
  attributed to official v1.

## Image classification and NLP (classroom defaults, not smoke mode)

Three epochs for classification, five for LSTM, documented course subsets, ResNet18 with pretrained ImageNet weights,
and the optional pretrained sentiment checkpoint per language.

Timings below are the 2026-12-08 runs in the repository root `.venv` on this machine.

| Notebook | English seconds | Chinese seconds |
|---|---:|---:|
| vision 01 LeNet + MNIST | 6.31 | 21.66 |
| vision 02 LeNet + CIFAR-10 | 7.43 | 7.58 |
| vision 03 ResNet18 + CIFAR-10 | 80.17 | 79.68 |
| vision 04 custom folders | 6.57 | 6.87 |
| pytorch 01 NLP overview | 0.96 | 1.36 |
| pytorch 02 word embeddings | 14.37 | 6.71 |
| pytorch 03 LSTM sentiment | 191.65 | 174.63 |
| pytorch 04 pretrained sentiment | 8.98 (distilbert SST-2) | 10.66 (JD Chinese) |
| paddle 01 NLP overview | 1.10 | 1.48 |
| paddle 02 word embeddings | 16.04 | 7.41 |
| paddle 03 LSTM sentiment | 22.99 | 27.23 |
| ml Titanic (scikit-learn/XGBoost/LightGBM/ONNX) | 93.92 | 95.48 |

Measured scores from those runs: the four vision lessons reproduced their recorded numbers exactly
(held-out accuracy LeNet+MNIST 0.893, LeNet+CIFAR-10 0.371, ResNet18+CIFAR-10 0.836, custom folders 0.762, identical
on both language sides), and the Titanic lesson reproduced every model score exactly (SVM 10-fold CV 81.46%,
GridSearchCV best CV 82.13% / test 81.78%, pipeline 82.18%, XGBoost CV 82.38%, LightGBM CV 82.71%).

The Chinese NLP lessons are not a translation of IMDb: they train on ChnSentiCorp with jieba segmentation, so the
runs are shorter and the accuracies are not comparable across languages. In this run the English PyTorch LSTM reached
test accuracy 0.744 and the Chinese PyTorch LSTM 0.834 on its own split (0.840 in the earlier `env_dl_uv` run: the
Chinese route is seeded but MPS reductions are not bit-reproducible); the Paddle lessons reached 0.808 (English, IMDb)
and 0.876 (Chinese, ChnSentiCorp).

- [vision](vision-executed.json) · [vision zh-CN](vision-zh-CN-executed.json) ·
  [pytorch](pytorch-executed.json) · [pytorch zh-CN](pytorch-zh-CN-executed.json) ·
  [paddle](paddle-executed.json) · [paddle zh-CN](paddle-zh-CN-executed.json).

## Evidence and limits

- `*-executed.json`: per-notebook status, elapsed time, output counts, run mode and interpreter. Reports accumulate;
  `--notebook` runs no longer drop the other rows.
- `saved-output-checks.json`: 28 delivered notebooks on both sides, every non-empty code cell executed, no saved
  errors, embedded image counts.
- `docs-asset-checks.json`: repository-wide local link reachability, zero remote images, `assets/<name>-<index>`
  naming, bilingual `docs/` pairing. `legacy_external_links` counts links inside archived PaddleYOLO courseware,
  which is read-only history.
- `uv-*-environment.txt`: installed packages per environment. `static-checks.json`: notebook schema, English-language
  scan, local links. `original-course-integrity.json`: hash comparison of all 93 original course files.
- `COURSE_SMOKE=1` (COCO8, random ResNet weights) and `COURSE_EPOCHS=<n>` change what a score means; never mix them
  with the default-parameter results above.
- Detection runs use Apple silicon MPS and every other lesson ran in the same repository root `.venv` interpreter on
  one machine. These are teaching runs, not benchmarks or accuracy guarantees.
