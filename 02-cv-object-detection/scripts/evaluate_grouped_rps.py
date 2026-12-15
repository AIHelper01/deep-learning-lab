# 用分组后留出的数据算检测指标，并记录检查点来源。
"""Evaluate a frozen YOLO11-s checkpoint once on the prespecified grouped holdout."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from prepare_grouped_rps import PROFILE, STRICT_DATA, verify_grouped
from train_original_rps import LAB, ROOT, verify_source

AP_LINE = re.compile(r"Average Precision.*?IoU=(0\.50:0\.95|0\.50)\s*\|\s*area=\s*all\s*\|\s*maxDets=\s*100\s*\]\s*=\s*([0-9.]+)")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_ap(text):
    values={key:float(value) for key,value in AP_LINE.findall(text)}
    if set(values)!={"0.50","0.50:0.95"}:
        raise ValueError("Expected AP50 and AP50–95 in evaluation log")
    return {"AP50":values["0.50"],"AP50_95":values["0.50:0.95"]}


def metrics(path, prediction_path):
    coco=COCO(str(path))
    preds=json.loads(prediction_path.read_bytes())
    if not preds:
        raise ValueError("No predictions were written for the holdout")
    image_ids=set(coco.getImgIds())
    classes=set(coco.getCatIds())
    if not all(r["image_id"] in image_ids and r["category_id"] in classes and
               math.isfinite(r["score"]) and all(math.isfinite(v) for v in r["bbox"]) for r in preds):
        raise ValueError("Invalid predictions or predictions outside the specified split")
    ev=COCOeval(coco,coco.loadRes(preds),"bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    out=[]
    for k,cat in enumerate(ev.params.catIds):
        grid=ev.eval["precision"][:,:,k,0,-1]
        valid=grid[grid>=0]
        ap50=grid[0]
        if not len(valid) or not np.any(ap50>=0):
            raise ValueError("Insufficient class coverage in the test split")
        out.append({"label":coco.cats[cat]["name"],"boxes":len(coco.getAnnIds(catIds=[cat])),
                    "AP50":round(float(ap50[ap50>=0].mean()),6),"AP50_95":round(float(valid.mean()),6)})
    return {"AP50":round(float(ev.stats[1]),6),"AP50_95":round(float(ev.stats[0]),6),"classes":out}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--data",type=Path,default=STRICT_DATA)
    parser.add_argument("--source",type=Path,default=LAB/"source")
    parser.add_argument("--deps",type=Path,default=ROOT/"outputs/paddle-ppyoloe/deps")
    args=parser.parse_args()
    run,data,source,deps=[p.resolve() for p in (args.run,args.data,args.source,args.deps)]
    manifest=verify_grouped(data)
    verify_source(source)
    record=json.loads((run/"run.json").read_bytes())
    if record.get("data_profile")!=PROFILE or record.get("train")!="train" or record.get("split_sha256")!=manifest["split_sha256"]:
        raise ValueError("This checkpoint does not belong to the specified grouped split")
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_multi_constructor("!",lambda l,s,n:l.construct_mapping(n))
    config=run/"rps_yolo11s.yml"
    config_obj=yaml.load(config.read_text(),Loader=Loader)
    for key,split in (("TrainDataset","train"),("EvalDataset","valid")):
        ds=config_obj[key]
        if Path(ds["dataset_dir"]).resolve()!=data or ds["anno_path"]!=f"annotations/rpscoco_{split}.json":
            raise ValueError("The saved training config did not keep test out of training/validation")
    ckpt=run/"weights/rps_yolo11s/model_final.pdparams"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    checkpoint_sha=digest(ckpt)
    validation_log=(run/"train.log").read_text()
    if f"Total sample number: {manifest['splits']['valid']['images']}," not in validation_log or "Traceback" in validation_log:
        raise ValueError("No finished training-time validation")
    val=read_ap(validation_log)
    announce=run/"heldout-test"
    announce.mkdir(exist_ok=False)
    ann=data/"annotations/rpscoco_test.json"
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(deps),str(source),os.environ.get("PYTHONPATH","")]),
             OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    log=announce/"test.log"
    with log.open("w",encoding="utf-8") as stream:
        subprocess.run([sys.executable,str(source/"tools/eval.py"),"-c",str(config),"--output_eval",str(announce),
                        "-o",f"weights={ckpt}","EvalDataset.anno_path=annotations/rpscoco_test.json"],
                        cwd=announce,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if (f"Total sample number: {manifest['splits']['test']['images']}," not in log.read_text() or digest(ckpt)!=checkpoint_sha):
        raise ValueError("Test size or checkpoint fingerprint was not as expected")
    test_metrics=metrics(ann,announce/"bbox.json")
    logged=read_ap(log.read_text())
    if any(abs(test_metrics[k]-logged[k])>.00051 for k in logged):
        raise ValueError("Test re-scoring differs from the evaluator")
    obj={"training":{k:v for k,v in record.items() if k!="dataset_manifest"},"dataset":manifest,
         "checkpoint_sha256":checkpoint_sha,"validation":val,"test":test_metrics,
         "scope":"Fixed held-out source groups from the same original archive; no external dataset and no test-based tuning."}
    (announce/"metrics.json").write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(obj,indent=2))


if __name__=="__main__":
    main()
