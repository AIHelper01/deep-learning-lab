# Object detection: gestures and vehicle counting

[Chinese course](../../02-cv-object-detection/README.md) · [Project](../README.md)

**Two applications: locate objects in photos and count events in video.** 01 returns gesture boxes and classes. 02 uses tracking IDs to count vehicle crossings by direction and class. Each needs a different acceptance check.

First lab? [Read one example and learn how to read the charts](../../docs/first-lesson.md).

## What to check during training and inference

1. Inspect a labeled image. Verify box placement, class IDs and the image counts in each split.
2. Start from pretrained weights. Follow localization loss, classification loss and validation mAP. Complete a one-epoch gesture run before trying longer training.
3. Reload the checkpoint written by this run. Unlike mAP50, mAP50–95 averages several overlap thresholds. Check whether each result is from validation or test; the gesture and vehicle lessons have different test sets.
4. Inspect a single prediction. Each box has its own class and confidence. Compare the boxes with annotations to find missed objects and false positives.
5. For traffic, count boxes in one frame, then follow track IDs across frames. Add both crossing directions and divide by the clip length in minutes to obtain vehicles per minute.

## Classify it, locate it, then count it

Classification answers “what is in this image?” Detection also asks “where is it, and how many are there?” A **miss** is a real object without a matching box. A **false detection** is a box with no matching object. A correct class is not enough if the box is far off. Start by reading mAP50 versus mAP50–95 as a difference in how precisely the boxes must overlap.

Traffic counting is not the sum of the boxes in every frame. One car may appear in dozens of frames. Use a tracking ID to follow the same car, then count its crossing in the correct direction. The demo video shows the workflow; it does not replace evaluation on real roads. Before formal evaluation, check whether near-identical images or adjacent frames from one source fall into different splits.

## Start with the notebooks

- [01: Rock, paper, scissors with Ultralytics YOLO11n](notebooks/01-yolo11-rock-paper-scissors.ipynb). Uses the original grouped archive. Inspect three annotation examples, then fine-tune and compare predictions on the same photos.
- [02: Vehicle counting (Ultralytics YOLO26)](notebooks/02-yolo26-vehicle-counting.ipynb). Builds on detection with tracking IDs and line crossings.

To run the English vehicle lesson from the repository root:

```bash
uv sync --locked
uv run python english/scripts/import_vehicle_counting.py --from-staging
uv run python english/scripts/execute_and_save.py --group detection --language en --notebook 02-yolo26-vehicle-counting
```

Use `COURSE_SMOKE=1` only for a COCO8 pipeline check. See the [data guide](data/README.md) for the actual vehicle dataset.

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

With identical YOLO26n starting weights, 12 validation images and confidence 0.25, fine-tuning reduced mean absolute total-count error from **1.00 to 0.83** per image. Mean summed class error fell from **1.50 to 1.00**. These are distinct checks, not independent road results.

The synthetic clip has four forward and two backward crossings. The new run still predicts five forward and one backward: the total is six, but the direction audit fails. An invalid explicit video path raises an error; COCO8 diagnostic mode skips vehicle video. Point VEHICLE_CHECKPOINT at an existing course best.pt, keeping args.yaml in its original run folder, to skip retraining. New runs are separate under outputs/vehicle-v2/.

### Two additional audit checks

- The gesture notebook checks misses, wrong classes, and false alarms with fixed checkpoints. The generated ring has no gesture: it gets no box after 1 epoch and one false alarm after 5. This is a synthetic probe, not a real-world test. Do not keep tuning the confidence threshold on the already inspected holdout.
- The traffic notebook only counts tracks that cross the finite line segment and plots a prediction timeline. Use `TRAFFIC_GROUND_TRUTH` with a real road clip for event-by-event checks (CSV columns `frame,direction,class`); no annotations means predictions only. The 9-second synthetic flow rate is not a road measurement. Group real road data by recording or road segment to keep near-duplicate frames out of different splits.

## Supporting lessons and dataset formats

- [Computer vision overview](lessons/01-cv-overview.md) · [CNN foundations](lessons/02-cnn-basics.md)
- [Detection and YOLO26](lessons/03-yolo-theory.md) · [Practical experiment checklist](lessons/04-yolo-practice.md)
- [Vehicle counting run report](lessons/05-vehicle-counting-run-report.md)

[VOC / COCO / YOLO conversion and Xiaotudui Labs inspection](dataset-formats/README.md) form a separate
topic; training reads YOLO directly. Sources, licences, hashes and splits live in the
[dataset guide](../docs/datasets.md), executed numbers in [reports/](../reports/README.md).

## Historical material

The [legacy YOLO26 run](archive/01-yolo26-rps-legacy-executed.ipynb) used a different dataset export; its metrics do not describe the current lesson. The standalone PP-YOLOE+ experiment is not part of the active course.
