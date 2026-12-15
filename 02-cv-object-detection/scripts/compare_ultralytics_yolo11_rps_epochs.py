# 固定图片和验收规则，只比较不同训练轮次的结果。
"""Build a classroom comparison from two completed, fixed-split YOLO11n runs."""
import argparse
import json
from math import prod
from pathlib import Path

from PIL import Image
from prepare_ultralytics_yolo11_rps import EXPORT, NAMES
from train_ultralytics_yolo11_rps import render


def iou(a, b):
    share = prod(max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1))
    return share / max(prod(a[i+2]-a[i] for i in (0, 1)) +
                       prod(b[i+2]-b[i] for i in (0, 1)) - share, 1e-10)


def evaluate_example(example):
    [truth] = example["ground_truth"]
    preds = example["fine_tuned"]
    same = [(iou(p["xyxy"], truth["xyxy"]), p) for p in preds
            if p["class"] == truth["class"]]
    overlap, best = max(same, key=lambda row: row[0], default=(0, None))
    return {"best_same_class_iou": round(overlap, 4),
            "matched_confidence": best["confidence"] if best is not None else None,
            "correct_match": overlap >= 0.50,
            "extra_detections": len(preds) - int(overlap >= 0.50),
            "predictions": preds}


def make(out, short, long, export):
    base, extended = [json.loads(p.read_text()) for p in (short, long)]
    if (base["dataset"] != extended["dataset"] or base["model"] != extended["model"] or
        base["device"] != extended["device"] or base["ultralytics"] != extended["ultralytics"] or
        base["comparison"]["confidence"] != extended["comparison"]["confidence"]):
        raise ValueError("The dataset, split, model, device and display threshold must match")
    configs = ["imgsz", "batch", "seed", "cls_remap", "pretrained_sha256"]
    if (any(base["training"][k] != extended["training"][k] for k in configs) or
        [base["training"]["epochs"], extended["training"]["epochs"]] != [1, 5]):
        raise ValueError("Expected the same starting configuration and 1 vs 5 epochs")
    if json.loads((export/"manifest.json").read_text()) != base["dataset"]:
        raise ValueError("Wrong YOLO image export")
    out.mkdir(parents=True, exist_ok=True)
    items, rows = [], []
    for prev, curr in zip(base["comparison"]["examples"], extended["comparison"]["examples"], strict=True):
        if any(prev[k] != curr[k] for k in ("image","source_group","ground_truth")):
            raise ValueError("Comparison photos and human annotations must match")
        photo = export/"images/val"/prev["image"]
        name = prev["ground_truth"][0]["class"]
        panels = [(f"{name}: source label", prev["ground_truth"]),
                  ("1 epoch",prev["fine_tuned"]),("5 epochs",curr["fine_tuned"])]
        rows.append(render(photo,panels,None))
        items.append({"class":name,"image":prev["image"],"source_group":prev["source_group"],
                      "one":evaluate_example(prev),"five":evaluate_example(curr)})
    if tuple(r["class"] for r in items) != NAMES:
        raise ValueError("Expected the original fixed Rock, Paper and Scissors examples")
    w,h=rows[0].size
    grid=Image.new("RGB",(w,h*len(rows)))
    for i,row in enumerate(rows):
        grid.paste(row,(0,i*h))
    grid.save(out/"comparison.png")

    def scores(r):
        return {k:{field:r[k][field] for field in ("images","AP50","AP50_95","classes")}
                for k in ("validation","test")}

    history=[{"epoch":int(float(row["epoch"])),
              "val_AP50":float(row["metrics/mAP50(B)"]),
              "val_AP50_95":float(row["metrics/mAP50-95(B)"])}
             for row in extended["training"]["history"]]
    if [r["epoch"] for r in history]!=[1,2,3,4,5]:
        raise ValueError("Expected five logged training epochs")

    # Keep the one-epoch run separate rather than pretending it was a checkpoint of the longer run.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.9),layout="constrained")
    epochs=[p["epoch"] for p in history]
    for name,color,style in (("val_AP50","#2271a3","o-"),("val_AP50_95","#18796c","s--")):
        ax.plot(epochs,[x[name]*100 for x in history],style,color=color,
                label="5-epoch run: mAP50" if name=="val_AP50" else "5-epoch run: mAP50–95")
    ax.scatter([1],[base["validation"]["AP50"]*100],color="#ba5a31",marker="D",zorder=4,
               label="Separate 1-epoch run: mAP50")
    ax.set(xlabel="Training epoch", ylabel="Validation score (%)",xticks=epochs,
           title="Validation across training budgets")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.24)
    ax.legend(fontsize=9)
    fig.savefig(out/"validation.png",dpi=170)
    plt.close(fig)

    payload={"confidence":base["comparison"]["confidence"],"match_iou":0.5,
             "config":{k:base["training"][k] for k in configs},"examples":items,
             "validation_history":history,"one":scores(base),"five":scores(extended),
             "one_checkpoint_sha256":base["training"]["checkpoint_sha256"],
             "five_checkpoint_sha256":extended["training"]["checkpoint_sha256"]}
    (out/"comparison.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({"validation":[base["validation"]["AP50"],extended["validation"]["AP50"]],
                      "test":[base["test"]["AP50"],extended["test"]["AP50"]],"examples":items},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one",type=Path,required=True)
    p.add_argument("--five",type=Path,required=True)
    p.add_argument("--export",type=Path,default=EXPORT)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    make(a.out,a.one,a.five,a.export)


if __name__=="__main__":
    main()
