# 训练和评估分别进行；出报告时保留模型设置和示例预测。
"""Train Ultralytics YOLO11n on the original, source-grouped RPS archive."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from prepare_ultralytics_yolo11_rps import EXPORT, GROUPED, MODULE, NAMES, prepare, read_split, sha, yolo_line
WEIGHTS = MODULE / "outputs/weights/yolo11n.pt"
OFFICIAL_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def predictions(model, photo, opts):
    r = model.predict(str(photo), **opts)[0]
    return [{"class": r.names[int(b.cls.item())], "confidence": round(b.conf.item(), 3),
             "xyxy": [round(x, 1) for x in b.xyxy[0].tolist()]} for b in r.boxes]


def render(photo, panels, path):
    im = Image.open(photo).convert("RGB")
    edge = 380
    canvas = Image.new("RGB", (edge*len(panels), edge+65), "#f4f7fb")
    for i, (title, rows) in enumerate(panels):
        framed = ImageOps.contain(im, (edge-16, edge-16))
        panel = Image.new("RGB", (edge, edge+65), "#f4f7fb")
        offset = (edge-framed.width)//2, 35
        panel.paste(framed,offset)
        painter = ImageDraw.Draw(panel)
        painter.text((10,9),title,fill="#16273b",font_size=17)
        sx, sy = framed.width/im.width, framed.height/im.height
        for record in rows:
            x1,y1,x2,y2=record["xyxy"]
            box=(x1*sx+offset[0],y1*sy+offset[1],x2*sx+offset[0],y2*sy+offset[1])
            painter.rectangle(box,outline="#58f1a0" if i==0 else "#ffbf56",width=3)
            label=record["class"] if "confidence" not in record else f"{record['class']} {record['confidence']:.2f}"
            painter.text((box[0]+2,max(35,box[1]-15)),label,fill="#ffffff",stroke_width=2,stroke_fill="#102538",font_size=14)
        if not rows:
            painter.text((10,edge+33),"No boxes above the threshold",fill="#16273b",font_size=14)
        canvas.paste(panel, (edge*i,0))
    if path is not None:
        canvas.save(path)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grouped", type=Path, default=GROUPED)
    p.add_argument("--export", type=Path, default=EXPORT)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--evaluate-only", action="store_true", help="Finish a run from its existing best.pt")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--imgsz", type=int, default=192)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    grouped, export = a.grouped.resolve(), a.export.resolve()
    manifest = prepare(grouped, export)
    if a.prepare_only:
        print(f"Dataset config: {export/'data.yaml'}")
        return
    if not a.run_dir:
        p.error("--run-dir is required unless --prepare-only is set")
    run = a.run_dir.resolve()
    if (run.exists() and not a.evaluate_only) or a.epochs < 1 or a.imgsz < 64 or a.imgsz % 32 or a.batch < 1:
        p.error("Use a new run directory and valid epochs, image size (multiple of 32), and batch")
    if a.evaluate_only and ((run/"report.json").exists() or not (run/"train/args.yaml").is_file()):
        p.error("Evaluation-only requires an incomplete report and an existing training run")
    weights = a.weights.resolve()
    if not weights.is_file() or sha(weights)!=OFFICIAL_SHA:
        p.error("Pass the official yolo11n.pt checkpoint from the Ultralytics assets release")
    run.mkdir(parents=True, exist_ok=a.evaluate_only)
    os.environ["YOLO_CONFIG_DIR"]=str(run/"ultralytics-config")
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    settings.update({"sync": False, "weights_dir": str(run/"weights-cache"), "runs_dir": str(run)})
    torch.set_num_threads(4)
    device = 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    data = str(export/"data.yaml")
    train_opts = dict(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
                      patience=0, workers=0, plots=False, project=str(run), name="train",
                      optimizer="AdamW", lr0=0.002, amp=False, cls_remap=False,
                      warmup_epochs=0.25, seed=42, deterministic=True, mosaic=0.3,
                      verbose=False)
    base = YOLO(str(weights))
    assert base.task == "detect" and len(base.names)==80 and "scissors" in base.names.values()
    if not a.evaluate_only:
        base.train(**train_opts)
    else:
        args = yaml.safe_load((run/"train/args.yaml").read_text())
        expected = {"data":data, "epochs":a.epochs, "imgsz":a.imgsz, "batch":a.batch,
                    "model":str(weights), "cls_remap":False, "seed":42}
        if any(args.get(k)!=v for k,v in expected.items()):
            raise ValueError("Training arguments do not match this dataset, model and run")
    best = run/"train/weights/best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    trained = YOLO(str(best))
    assert tuple(trained.names.values()) == NAMES
    opts = dict(imgsz=a.imgsz, device=device, conf=0.25, verbose=False)
    baseline = YOLO(str(weights))
    valid_json = read_split(grouped, "valid")
    groups = json.loads((grouped/"groups.json").read_text())
    annotations = defaultdict(list)
    for box in valid_json["annotations"]:
        annotations[box["image_id"]].append(box)
    by_name = sorted(valid_json["images"], key=lambda row: row["file_name"])
    # Choose by label and file name, never by prediction or confidence.
    rock = next(row for row in by_name if row["file_name"] == manifest["validation_example"])
    def eligible(category, used):
        return [row for row in by_name if groups[str(row["id"])] not in used
                and {a["category_id"] for a in annotations[row["id"]]} == {category}]
    g = groups[str(rock["id"])]
    paper, scissors = next((p, s) for p in eligible(2, {g})
                           for s in eligible(3, {g, groups[str(p["id"])]}))
    samples = []
    before_panels, after_rows = [], []
    for row in (rock, paper, scissors):
        photo = export/"images/val"/row["file_name"]
        recorded = annotations[row["id"]]
        truth=[]
        for box in recorded:
            x,y,w,h=box["bbox"]
            truth.append({"class":NAMES[box["category_id"]-1],"xyxy":[x,y,x+w,y+h]})
        initial=predictions(baseline,photo,opts)
        fine=predictions(trained,photo,opts)
        samples.append({"image":photo.name,"source_group":groups[str(row["id"])],
                        "ground_truth":truth,"pretrained":initial,"fine_tuned":fine,
                        "annotation_example":yolo_line(recorded[0]["bbox"],row["width"],row["height"],
                                                        recorded[0]["category_id"])})
        title = truth[0]["class"] + ": source label"
        before_panels.append(render(photo, [(title,truth)],None))
        after_rows.append(render(photo, [(title,truth),("COCO pretrained",initial),
                                          ("RPS fine-tuned",fine)],None))
    w,h=before_panels[0].size
    grid=Image.new("RGB",(w*3,h))
    for i,f in enumerate(before_panels): grid.paste(f,(i*w,0))
    grid.save(run/"dataset-samples.png")
    w,h=after_rows[0].size
    grid=Image.new("RGB",(w,h*3))
    for i,f in enumerate(after_rows): grid.paste(f,(0,i*h))
    grid.save(run/"prediction-samples.png")
    # Start a separate evaluation only after the checkpoint is fixed.
    def score(split):
        evaluator = YOLO(str(best))
        seen = []
        evaluator.add_callback("on_val_end",lambda validator: seen.append(validator.seen))
        res = evaluator.val(data=data, split=split, imgsz=a.imgsz, batch=a.batch,
                            device=device, workers=0, plots=False, verbose=False,
                            project=str(run),name="audit-"+split)
        expected = manifest["splits"]["valid" if split=="val" else split]
        n=expected["images"]
        if seen != [n] or list(res.nt_per_class) != [expected["boxes"][k] for k in NAMES]:
            raise ValueError(f"Evaluation did not match the {split} split manifest")
        ids = list(map(int,res.box.ap_class_index))
        assert sorted(ids)==[0,1,2]
        return {"images":n,"AP50":float(res.box.map50),"AP50_95":float(res.box.map),
                "classes":[{"class":NAMES[k],"boxes":int(res.nt_per_class[k]),
                            "AP50":float(res.box.ap50[i]),"AP50_95":float(res.box.ap[i])}
                           for i,k in enumerate(ids)]}
    val, test = score("val"), score("test")
    with (run/"train/results.csv").open() as stream:
        history=list(csv.DictReader(stream))
    report={"model":"Ultralytics YOLO11n","ultralytics":ultralytics.__version__,"torch":torch.__version__,
            "device":str(device),"archive_sha256":manifest["archive_sha256"],"dataset":manifest,
            "classes":dict(enumerate(NAMES)),"training":{"epochs":a.epochs,"imgsz":a.imgsz,"batch":a.batch,
                         "seed":42,"cls_remap":False,"pretrained_sha256":OFFICIAL_SHA,
                         "checkpoint_sha256":sha(best),"history":history},
            "validation":val,"test":test,
            "comparison":{"split":"val","confidence":0.25,
                          "selection":"Original validation Rock photo; first label-only Paper and Scissors pair in filename order with three distinct capture groups.",
                          "examples":samples}}
    (run/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("validation","test","comparison")},indent=2))


if __name__ == "__main__":
    main()
