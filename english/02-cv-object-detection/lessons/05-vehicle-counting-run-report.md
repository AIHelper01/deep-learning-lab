# Vehicle counting run report (YOLO26 + ByteTrack)

This report records one **complete, real execution** of the
[vehicle counting notebook](../notebooks/02-yolo26-vehicle-counting.ipynb): real dataset, real training, real
inference and tracking, with execution counters and outputs on every cell. Every quoted line is copied verbatim from
the outputs saved in that notebook, and the figures come from the same run; they live in the sibling
[`../assets/`](../assets/) directory and are referenced with relative paths.

## Run environment

| Item | Value |
|---|---|
| Date | 2026-12-08 |
| Kernel | the repository root uv project's `.venv` (after `uv sync --locked` this is the only course environment; see [environment setup](../../docs/environment-setup.md)) |
| Python / torch / ultralytics | 3.12.12 / 2.14.1 / 8.4.177 |
| Device and parameters | Apple Silicon **MPS**, `epochs=5`, `imgsz=320`, `batch=8`, `seed=42` (classroom defaults, not a smoke test) |
| End-to-end time | 1144.93 s (the five training epochs took 1096 s of it, about 219 s per epoch) |
| How it was run | `english/scripts/execute_and_save.py --group detection --language en --notebook 02-yolo26-vehicle-counting` |
| Execution record | `english/reports/detection-executed.json` (`status: passed`) |

Artifacts under `english/02-cv-object-detection/outputs/`: `runs/vehicle-counting-v4-yolo26n-4/` (weights and training
plots), `runs/evaluation-vehicle-4/` (test-split evaluation), `vehicle-counting-data.yaml`,
`vehicle-counting-metrics.json`, `traffic-demo.mp4`, `traffic-demo.ground-truth.json`, `vehicle-flow-report.json`.
The `-4` suffix is Ultralytics' collision handling: it appends a counter whenever a run folder of that name already
exists, so earlier attempts on this machine remain as sibling folders.

Device selection is CUDA → MPS → CPU, and this machine took MPS. Ultralytics turns on the "warnings-only"
determinism switch with `seed=42`, but the MPS autograd kernel `index_put_with_accumulate_mps` has no deterministic
implementation, so a rerun reproduces the run overall rather than bit for bit; the setup cell only silences the
repeated warning, it does not change that. The Chinese edition ran the same data, seed and parameters, and its test
metrics are identical to the ones below.

## 1 Dataset and class mapping

The data is Roboflow `vehicle-counting-rtvul / vehicle-counting-tksu5` **v4** (CC BY 4.0), imported from the
`/workspace/DataSet/yolo` staging area with `english/scripts/import_vehicle_counting.py --from-staging`. The importer
checks the provenance, the class mapping, the per-split counts and the archive SHA-256 before writing anything.

Expected output:

```text
Class mapping: {0: 'truck', 1: 'bicycle', 2: 'bus', 3: 'car', 4: 'motorcycle'}
Validated split sizes: {'train': {'images': 4708, 'boxes': 52668}, 'val': {'images': 1661, 'boxes': 18810}, 'test': {'images': 196, 'boxes': 2120}, 'segmentation_lines_normalised': 0}
Source: https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5 | license: CC BY 4.0
Archive SHA-256: 3945432ed7ce76c9 ...
```

`segmentation_lines_normalised: 0` means the validator found **no remaining** segmentation polygon rows at check time;
the three segmentation rows in the source package were rewritten as bounding boxes during import and recorded in that
data directory's `provenance.json`.

Class distribution (the source splits are used exactly as published, with no resampling):

![Class distribution of annotation boxes per split](../assets/vehicle-counting-1.png)

The test split only has 2,120 boxes, so `bicycle` and `bus` are barely represented and their per-class metrics are
noisy. That is the premise for how the errors below should be read.

Annotated samples (one image per panel, the number inside each box is its class id):

![Grid of annotated samples](../assets/vehicle-counting-2.png)

## 2 Zero-shot baseline: inference without touching the weights

First the COCO-pretrained `yolo11n.pt` (80 classes) is mapped onto this course's five classes, to see what
"no training at all" delivers.

Expected output:

```text
image                                  GT  pred abs error
000000021136_jpg.rf.591a09eb79057b      5     3         2
000000279222_jpg.rf.fb7dc97a15f0d2      4     4         0
000000305803_jpg.rf.a12ac5644291b0     13     0        13
000000306789_jpg.rf.fbe2b1ca62b53a      1     1         0
000000306893_jpg.rf.4c136a12ec3d5c      2     4         2
000000314251_jpg.rf.6fc0048d77bbd3      9     0         9
Zero-shot mean absolute counting error: 4.33 vehicles/image
```

Ground truth is read from the YOLO-layout `test/labels/*.txt` files (**not** from files next to the images). The error
is dominated by dense small objects: one image loses all 13 motorcycles, another all 9.

## 3 Fine-tuning YOLO26n

Training starts from `yolo26n.pt` for five epochs at 320 pixels with `workers=0`.

Expected output:

```text
Saved checkpoint: …/deep-learning-lab/english/02-cv-object-detection/outputs/runs/vehicle-counting-v4-yolo26n-4/weights/best.pt
```

Validation metrics rise every epoch, with no plateau after five epochs:

| epoch | cumulative time (s) | mAP50 (val) | mAP50-95 (val) |
|---:|---:|---:|---:|
| 1 | 229 | 0.4786 | 0.2546 |
| 2 | 449 | 0.5485 | 0.2920 |
| 3 | 666 | 0.6337 | 0.3384 |
| 4 | 881 | 0.6482 | 0.3595 |
| 5 | 1096 | 0.6599 | 0.3672 |

![Training curves from this run](../assets/vehicle-counting-3.png)

## 4 Evaluating the fine-tuned weights

Evaluation runs on the **held-out test split**, which never overlaps with training or validation.

Expected output:

```text
test precision: 0.8024
test recall:    0.6242
test mAP50:     0.7017
test mAP50-95:  0.4012
Metric report written: …/deep-learning-lab/english/02-cv-object-detection/outputs/vehicle-counting-metrics.json
```

![Normalised confusion matrix on the test split](../assets/vehicle-counting-4.png)

The per-class breakdown says where the loss is (mAP50 / mAP50-95 from `vehicle-counting-metrics.json`):
`car` 0.8444 / 0.5738, `bicycle` 0.7248 / 0.2951, `truck` 0.7066 / 0.4315, `bus` 0.7059 / 0.4803, and
`motorcycle` 0.5266 / 0.2256. Small, thin objects plus class imbalance are the bottleneck, not a detector that fails
to see the scene: the detector finds vehicles, it just confuses which class and misses the smallest ones.

Prediction samples on the test split (blue ground truth, cyan predictions):

![Prediction samples on the test split](../assets/vehicle-counting-5.png)

## 5 Counting vehicles in an image

Four test images are detected and tallied per class, compared against their annotations class by class.

Expected output:

```text
000000021136_jpg.rf.591a09eb79057b4a8139188b25aabd95.jpg: predicted {'truck': 3, 'bus': 3} | ground truth {'bus': 4, 'truck': 1}
000000279222_jpg.rf.fb7dc97a15f0d237311be501e45f110a.jpg: predicted {'bus': 3, 'truck': 2} | ground truth {'bus': 3, 'truck': 1}
000000305803_jpg.rf.a12ac5644291b03859ee97bf32999079.jpg: predicted {} | ground truth {'motorcycle': 13}
000000306789_jpg.rf.fbe2b1ca62b53abcb7fb9fbc765b29e0.jpg: predicted {'motorcycle': 1} | ground truth {'motorcycle': 1}
Fine-tuned mean absolute counting error: 4.25 vehicles/image on these four test images
```

![Detection and counting on four test images](../assets/vehicle-counting-6.png)

How to read it: on the first two images (large vehicles) every vehicle is detected - the totals are 6 against 5 and 5
against 4 - and the remaining error is class assignment, not missing objects. On the third, none of the 13 motorcycles
survives at 320 pixels, and that single image contributes 13 of the 17 absolute errors summed over the four images,
which is why the mean sits at 4.25.

## 6 Counting vehicles in a video: tracking plus line crossings

The demo clip is composed from **real vehicle crops in the dataset** by
`english/scripts/build_traffic_demo_video.py` (108 frames at 12 fps, with a known number of line crossings), so the
deviation measured here reflects detection and tracking quality rather than real traffic volume.

The clip already existed from the build step above, so the notebook reused it instead of writing a new one; the
ground truth below comes from `outputs/traffic-demo.ground-truth.json`.

Expected output:

```text
Using video: …/deep-learning-lab/english/02-cv-object-detection/outputs/traffic-demo.mp4
Counting line: [0, 320, 640, 320] | frames: 108 | fps: 12
```

Ground truth for that clip: `expected_total_crossings: 6`, split as
`{'truck': 1, 'bicycle': 0, 'bus': 3, 'car': 1, 'motorcycle': 1}`.

```text
Analysed frames: 108 of declared 108 | fps: 12.0
forward  crossings:   5  per class: {'car': 1, 'truck': 1, 'motorcycle': 1, 'bus': 2}
backward crossings:   1  per class: {'bus': 1}
Unique counted vehicles: 6 | vehicle tracks ever seen: 13
Flow: {'duration_seconds': 9.0, 'total_crossings': 6, 'vehicles_per_minute': 40.0}
Ground-truth crossings: 6 -> detector/tracker deviation: +0
```

```text
{
  "counts": {
    "forward": {
      "crossings": 5,
      "per_class": {
        "car": 1,
        "truck": 1,
        "motorcycle": 1,
        "bus": 2
      },
      "last_crossing": {
        "class": "bus",
        "track_id": 44,
        "frame": 78,
        "timestamp": 6.5
      }
    },
    "backward": {
      "crossings": 1,
      "per_class": {
        "bus": 1
      },
      "last_crossing": {
        "class": "bus",
        "track_id": 21,
        "frame": 52,
        "timestamp": 4.333333333333333
      }
    }
  },
  "unique_vehicles_counted": 6,
  "flow": {
    "duration_seconds": 9.0,
    "total_crossings": 6,
    "vehicles_per_minute": 40.0
  }
}
```

![Tracked frames and line crossings (yellow line at y=320)](../assets/vehicle-counting-7.png)

Tracking turns "how many vehicles in this frame" into "how many distinct vehicles": 13 tracks were seen, 6 of them
crossed the line, and `unique_vehicles_counted` does not double-count a vehicle that appears in many frames.
`vehicles_per_minute` is derived from the clip's own frame rate, so it can be used directly as a flow metric.

This time the total deviation is **0** and the class attribution matches ground truth as well: the clip's ground truth
is `{'truck': 1, 'bicycle': 0, 'bus': 3, 'car': 1, 'motorcycle': 1}`, and detection plus tracking gave `car: 1, truck: 1,
motorcycle: 1, bus: 2` forward plus `bus: 1` backward, so the `car` was no longer folded into `bus`. The direction split
is the one place where the two still disagree: the clip spawns four forward and two backward crossings, the run reported
five and one, so one backward crossing was credited to the forward direction. Two things are still imperfect - that
direction swap, and the tracking identity (only 6 of the 13 tracks were judged to cross, so one vehicle can be split
across several ids, consistent with `motorcycle` being the lowest AP in section 4).

## 7 Fair comparison on the same four images

The notebook counts on **different image counts** (zero-shot on 6 images, fine-tuned on 4), so those two means are not
comparable. Recomputing both weight sets on the same four test images with the same `conf=0.25` and `imgsz=320` gives
the comparison that actually supports a conclusion:

| Weights | Mean absolute counting error, same four images |
|---|---:|
| Zero-shot `yolo11n.pt` (COCO 80 classes mapped to five) | 3.75 vehicles/image |
| Fine-tuned `best.pt` (this course's five classes, five epochs at 320 px) | 4.25 vehicles/image |

In other words, **on these four images the zero-shot model still counts slightly better in total** (3.75 against 4.25;
for reference the 2026-10-18 MPS run was 3.75 against 4.00). Both models lose the 13-motorcycle cluster, which alone
contributes 13 of the fine-tuned model's 17 absolute errors. What fine-tuning did buy is visible on the whole test split
(mAP50 0.7017 and precision 0.8024 against the zero-shot baseline) and in class consistency, not in a four-image count
dominated by one small-object failure. To improve counting, raise `imgsz` (320 → 640) and `epochs` before reaching for
a bigger backbone.

## 8 Reproducing

```bash
# 1) Data: import from the DataSet staging area (see ../data/README.md)
cd /path/to/deep-learning-lab
uv run python english/scripts/import_vehicle_counting.py --from-staging

# 2) Build the demo clip (optional; the notebook generates it when missing)
uv run python english/scripts/build_traffic_demo_video.py \
  --export-dir english/02-cv-object-detection/data/vehicle-counting-tksu5-v4 \
  --output     english/02-cv-object-detection/outputs/traffic-demo.mp4 --fps 12 --frames 108

# 3) Execute and save the outputs (classroom defaults; about 19 minutes on Apple silicon MPS)
uv run python english/scripts/execute_and_save.py \
  --group detection --language en --notebook 02-yolo26-vehicle-counting
uv run python scripts/embed_expected_outputs.py --module 02-cv-object-detection

# The whole-course environment is recreated from the repository root with: uv sync --locked
```

`COURSE_SMOKE=1` switches to the COCO8 pipeline check; its numbers are **not** vehicle counting results for this
dataset. `COURSE_EPOCHS=1` only proves the pipeline is wired together.

## Known limits

- Five epochs at 320 pixels did not converge (validation mAP50 was still climbing). Every number here describes
  *this run under the classroom defaults*, not the ceiling of this dataset.
- The video is synthetic (six vehicles, each crossing once) with known ground-truth crossings, which is what makes the
  deviation meaningful here - this run hit exactly 0 and every class was attributed correctly, with one backward
  crossing credited to the forward direction. Tracking still reported 13 tracks (10 in the previous run) for six real
  vehicles, so tracking ids do split. Use `TRAFFIC_VIDEO` to point at a real road clip instead.
- Tracking on Apple silicon MPS runs through the same `index_put_with_accumulate_mps` path noted in the setup cell, so
  a rerun can differ by one crossing; the total here is what this delivered run produced.
- `bicycle` and `bus` have very few test-split samples, so their per-class intervals are wide.
