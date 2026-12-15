# 先核原始压缩包和标注，再决定这批数据能不能进入课堂流程。
"""Recompute class AP and screen for near matches using the audited checkpoint outputs."""
import json, hashlib, re
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from prepare_original_rps import verify_prepared

def main():
    module=Path("02-cv-object-detection")
    data=module/"data/rock-paper-scissors-original"
    verify_prepared(data)
    run=module/"outputs/paddle-yolo11-original/full-192-1ep"
    p=Path("english/reports/yolo11-original-rps-executed.json")
    report=json.loads(p.read_text())
    ann=data/"annotations/rpscoco_valid.json"
    audit=run/"reload-audit"
    log=(audit/"eval.log").read_text()
    if "Total sample number: 396" not in log:
     raise RuntimeError("Reload evaluation has not completed")
    coco=COCO(str(ann))
    pred=coco.loadRes(str(audit/"bbox.json"))
    ev=COCOeval(coco,pred,"bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    np.testing.assert_allclose(ev.stats[:2], [float(report["full"]["AP50_95"]),float(report["full"]["AP50"])], atol=.0005)
    precision=ev.eval["precision"]
    classes=[]
    for k,cat in enumerate(ev.params.catIds):
     all_iou=precision[:,:,k,0,-1]
     at50=all_iou[0]
     classes.append({"label":coco.cats[cat]["name"],"validation_boxes":len(coco.getAnnIds(catIds=[cat])),
                     "AP50":round(float(at50[at50>=0].mean()),6),
                     "AP50_95":round(float(all_iou[all_iou>=0].mean()),6)})
    train=json.loads((data/"annotations/rpscoco_train.json").read_text())["images"]
    valid=json.loads(ann.read_text())["images"]
    def thumb(rows):
     result=[]
     for record in rows:
      with Image.open(data/"images"/record["file_name"]) as img:
       result.append(np.asarray(img.convert("L").resize((32,32), Image.Resampling.BICUBIC)))
     return np.asarray(result)
    t=thumb(train); v=thumb(valid)
    dist=np.minimum(cdist(v.reshape(len(v),-1),t.reshape(len(t),-1),"cityblock"),
                    cdist(v[:,:,::-1].reshape(len(v),-1),t.reshape(len(t),-1),"cityblock"))/1024
    hits=np.where(dist.min(axis=1)<=5)[0]
    pairs=[]
    for i in hits:
     j=int(dist[i].argmin())
     pairs.append({"validation_id":valid[i]["id"],"validation_file":valid[i]["file_name"],
                   "train_file":train[j]["file_name"],"mean_pixel_distance_0_to_255":round(float(dist[i,j]),6)})
    report["audit"]={
      "checkpoint_reload":{"images":396,"AP50":round(float(ev.stats[1]),6),"AP50_95":round(float(ev.stats[0]),6),"rounded_metrics_match_original":True},
      "classes":classes,"near_duplicate_screen":{"grayscale_size":32,"resize":"bicubic","compare_horizontal_mirror":True,"maximum_mean_pixel_distance_0_to_255":5,"flagged_validation_images":len(hits),"of":396,
          "interpretation":"Candidate cross-split near duplicates; not a count of confirmed duplicate images. Adjacent video frames can cross splits.",
          "examples":[r for r in pairs if "IMG_5636_MOV-19" in r["validation_file"] or "youtube-123" in r["validation_file"]]},
      "validation_annotation_sha256":hashlib.sha256(ann.read_bytes()).hexdigest(),
    }
    p.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["audit"],indent=2))


if __name__ == "__main__":
    main()
