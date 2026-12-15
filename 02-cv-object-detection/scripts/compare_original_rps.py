# 对照同一张图的标注与模型框，避免把不同图片的差异当作训练效果。
"""Reload an RPS checkpoint and compare the same original validation image."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont
import yaml

from train_original_rps import LAB, ROOT, OFFICIAL_WEIGHTS, verify_source
from prepare_original_rps import SPLIT_SHA256, verify_prepared
from prepare_grouped_rps import PROFILE, verify_grouped

METRIC = re.compile(r"IoU=(0\.50:0\.95|0\.50)\s*\|\s*area=\s*all\s*\|\s*maxDets=\s*100\s*\]\s*=\s*([0-9.]+)")


def best_overlap(pred, truth):
    x,y,w,h=pred
    X,Y,W,H=truth
    a=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return a/(w*h+W*H-a) if w*h+W*H>a else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT/"data/rock-paper-scissors-original")
    parser.add_argument("--source", type=Path, default=LAB/"source")
    parser.add_argument("--pretrained", type=Path, default=LAB/"yolo11_s_600e_coco.pdparams")
    parser.add_argument("--deps", type=Path, default=ROOT/"outputs/paddle-ppyoloe/deps")
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New output folder; default: RUN/comparison")
    parser.add_argument("--use-train-eval", action="store_true",
                        help="Use the saved validation log; still reload the checkpoint for sample inference")
    args=parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    run, data, source, pretrained, deps = [p.resolve() for p in (args.run,args.data,args.source,args.pretrained,args.deps)]
    summary=json.loads((run/"run.json").read_text())
    manifest=verify_grouped(data) if summary.get("data_profile")==PROFILE else verify_prepared(data)
    verify_source(source)
    with pretrained.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != OFFICIAL_WEIGHTS:
            parser.error("The baseline weights are not the official YOLO11-s COCO file.")
    if "split_sha256" in summary and summary["split_sha256"] != manifest.get("split_sha256",SPLIT_SHA256):
        parser.error("The dataset does not match this checkpoint.")
    val=json.loads((data/"annotations/rpscoco_valid.json").read_text())
    config=run/"rps_yolo11s.yml"
    checkpoint=run/"weights/rps_yolo11s/model_final.pdparams"
    if not checkpoint.is_file():
        parser.error(f"No finished model checkpoint: {checkpoint}")
    out=args.output_dir.resolve() if args.output_dir else run/"comparison"
    image=data/"images"/manifest["validation_example"]
    sample_id=next(r["id"] for r in val["images"] if r["file_name"]==image.name)
    gt=[a for a in val["annotations"] if a["image_id"]==sample_id]
    target_names={r["id"]:r["name"] for r in val["categories"]}
    category_tree=ast.parse((source/"ppdet/data/source/category.py").read_text())
    coco_func=next(node for node in category_tree.body if isinstance(node,ast.FunctionDef)
                   and node.name=="_coco17_category")
    coco_names=next(ast.literal_eval(node.value) for node in coco_func.body if isinstance(node,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=="catid2name" for t in node.targets))
    # Read exactly the same TestReader transforms for both model variants.
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_multi_constructor("!", lambda loader, suffix, node: loader.construct_mapping(node))
    train_conf=yaml.load(config.read_text(),Loader=Loader)
    eval_data=train_conf["EvalDataset"]
    if (Path(eval_data["dataset_dir"]).resolve() != data or
            (data/eval_data["anno_path"]).resolve() != (data/"annotations/rpscoco_valid.json").resolve() or
            Path(train_conf["_BASE_"][0]).resolve() != source/"configs/yolo11/yolo11_s_600e_coco.yml"):
        parser.error("Run paths do not match these dataset and source directories.")
    out.mkdir(exist_ok=False)
    before=out/"pretrained.yml"
    before.write_text(yaml.safe_dump({
        "_BASE_":[str(source/"configs/yolo11/yolo11_s_600e_coco.yml")],"use_gpu":False,"worker_num":0,
        "norm_type":"bn","weights":str(pretrained),"TestReader":train_conf["TestReader"],
    }),encoding="utf-8")
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(deps),str(source),os.environ.get("PYTHONPATH","")]),
             OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    def cmd(tool,cfg,log,*flags):
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable,str(source/f"tools/{tool}.py"),"-c",str(cfg),*map(str,flags)],
                           env=env,cwd=out,stdout=stream,stderr=subprocess.STDOUT,check=True)
        return log.read_text()
    evaluation=(run/"train.log").read_text() if args.use_train_eval else cmd(
        "eval",config,out/"reload-eval.log","--output_eval",out,"-o",f"weights={checkpoint}")
    summary["validation_source"] = "training-time validation" if args.use_train_eval else "fresh checkpoint reload"
    m=METRIC.findall("\n".join(s for s in evaluation.splitlines() if "Average Precision" in s))
    if {k for k,v in m}!={"0.50","0.50:0.95"} or not all(math.isfinite(float(v)) for _,v in m):
        raise ValueError("Missing or invalid AP in reloaded checkpoint evaluation")
    summary.update({"validation_images":len(val["images"]), "AP50":dict(m)["0.50"],"AP50_95":dict(m)["0.50:0.95"]})
    results={}
    for label,cfg in (("pretrained",before),("finetuned",config)):
        dest=out/label
        cmd("infer",cfg,out/f"{label}.log","--infer_img",image,"--output_dir",dest,
            "--save_results","True","--draw_threshold",args.conf)
        preds=json.loads((dest/"bbox.json").read_text())
        names = coco_names if label=="pretrained" else target_names
        results[label]=sorted([dict(r,label=names[r["category_id"]]) for r in preds if r["score"]>=args.conf],
                              key=lambda r:-r["score"])
    summary["example"]={"image":image.name,"confidence_threshold":args.conf,"ground_truth":gt,**results}
    summary["example"]["best_iou_same_class"]=max((best_overlap(p["bbox"],a["bbox"]) for p in results["finetuned"] for a in gt
                                              if p["category_id"]==a["category_id"]),default=None)
    with checkpoint.open("rb") as f:
        summary["checkpoint_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    font=ImageFont.load_default(size=20)
    small=ImageFont.load_default(size=16)
    with Image.open(image) as im:
        original=im.convert("RGB")
    width=500
    sx=width/original.width
    height=round(original.height*sx)
    def panel(title, rows, names, col):
        canvas=Image.new("RGB",(width,height+65),"#14232b")
        canvas.paste(original.resize((width,height),Image.Resampling.LANCZOS),(0,42))
        draw=ImageDraw.Draw(canvas)
        draw.text((12,9),title,fill="white",font=font)
        for row in rows:
            x,y,w,h=row["bbox"]
            x1,y1=max(0,x*sx),max(42,y*sx+42)
            x2,y2=min(width-1,(x+w)*sx),min(height+41,(y+h)*sx+42)
            if x2 <= x1 or y2 <= y1:
                continue
            name=names.get(row["category_id"],f"COCO #{row['category_id']}")
            text=name if "score" not in row else f"{name} {row['score']:.2f}"
            draw.rectangle((x1,y1,x2,y2),outline=col,width=3)
            draw.rectangle((x1,y1,min(width-1,x1+small.getlength(text)+10),y1+20),fill=col)
            draw.text((x1+4,y1+1),text,fill="#0a1822",font=small)
        if not rows:
            draw.text((12,height+45),"No detections at this threshold",fill="white",font=small)
        return canvas
    panels=(panel("Original annotation",gt,target_names,"#6cd4ff"),
            panel(f"COCO pretrained | conf >= {args.conf:.2f}",results["pretrained"],coco_names,"#ffcc77"),
            panel(f"RPS fine-tuned | conf >= {args.conf:.2f}",results["finetuned"],target_names,"#83e9a5"))
    figure=Image.new("RGB",(3*width+16,height+65),"white")
    for i,p in enumerate(panels):
        figure.paste(p,(i*(width+8),0))
    figure.save(out/"same-image.jpg",quality=92)
    if args.figure:
        figure.save(args.figure,quality=92)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
