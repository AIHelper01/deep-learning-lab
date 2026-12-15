# 先按拍摄来源聚拢近似图片，再划分，避免相似图混到训练和测试两边。
"""Split the original RPS data by source and perceptual near matches; keep a test holdout."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedGroupKFold

from prepare_original_rps import CATS, EXAMPLE, SHA, IMAGE_SET_SHA256, verify_prepared, write_json

MODULE = Path(__file__).resolve().parents[1]
STRICT_DATA = MODULE / "data/rock-paper-scissors-grouped"
PROFILE = "rps-source-and-nearmatch-v1"
SPLIT_KEYS = ("train","valid","test")
THRESHOLD = 5.0
THUMBNAIL_SIZE = 32


def source_key(name):
    stem = re.sub(r"\.rf\.[0-9a-f]{32}\.jpg$", "", name.casefold())
    video = re.fullmatch(r"(.+?_(?:mov|mp4|avi|mkv|webm))[-_]\d+(?:_(?:jpg|png|jpeg))*", stem)
    if video:
        return "video:" + video[1]
    if re.match(r"youtube[-_]\d+", stem):
        return "video:youtube-unknown-clip"
    if re.match(r"^\d+_png(?:_jpg)?$", stem):
        return "series:unnamed-numbered-png"
    if m := re.match(r"photo-on-(\d+-\d+-\d+)-at-", stem):
        return "session:photo-on-" + m[1]
    if m := re.match(r"screen[-_]shot[-_](\d{4}-\d{2}-\d{2})", stem):
        return "session:screenshots-" + m[1]
    if m := re.match(r"(20\d{6})[_-]", stem):
        return "session:camera-" + m[1]
    if m := re.match(r"egohands-public-(\d{13})", stem):
        return "session:egohands-" + datetime.fromtimestamp(int(m[1])/1000, tz=timezone.utc).date().isoformat()
    return "filename:" + stem


def hashes(dest):
    return {split:hashlib.sha256((dest/"annotations"/f"rpscoco_{split}.json").read_bytes()).hexdigest()
            for split in SPLIT_KEYS}


def verify_grouped(dest):
    manifest = json.loads((dest/"manifest.json").read_bytes())
    if (manifest.get("profile") != PROFILE or manifest.get("archive_sha256") != SHA or
        hashes(dest) != manifest.get("split_sha256") or manifest.get("image_set_sha256") != IMAGE_SET_SHA256):
        raise ValueError("Grouped split provenance does not match the pinned dataset")
    index_blob = (dest/"groups.json").read_bytes()
    if hashlib.sha256(index_blob).hexdigest() != manifest["group_index_sha256"]:
        raise ValueError("Group index checksum mismatch")
    index = json.loads(index_blob)
    ids, groups, names = set(), set(), set()
    for split in SPLIT_KEYS:
        obj = json.loads((dest/"annotations"/f"rpscoco_{split}.json").read_bytes())
        split_ids = {im["id"] for im in obj["images"]}
        split_groups = {index[str(i)] for i in split_ids}
        if split_ids & ids or split_groups & groups or len(split_ids) != manifest["splits"][split]["images"]:
            raise ValueError("Overlapping groups, duplicate image IDs, or count mismatch")
        names.update(im["file_name"] for im in obj["images"])
        ids.update(split_ids)
        groups.update(split_groups)
    if {f.name for f in (dest/"images").glob("*.jpg")} != names:
        raise ValueError("Grouped image inventory mismatch")
    total = hashlib.sha256()
    for name in sorted(names):
        with (dest/"images"/name).open("rb") as f:
            total.update(name.encode()+b"\0"+hashlib.file_digest(f,"sha256").digest())
    if total.hexdigest() != IMAGE_SET_SHA256:
        raise ValueError("Grouped image bytes changed")
    return manifest


def best_split(rows, groups, labels, boxes, anchor):
    total = boxes.sum(0)
    target_ratios = np.array([.80,.10,.10])
    best = None
    # Pick a split by image, group and label coverage only. Never use model scores.
    for seed in range(42,66):
        cv = StratifiedGroupKFold(10,shuffle=True,random_state=seed)
        fs = [j for _,j in cv.split(np.zeros(len(rows)), labels, groups)]
        v = next(j for j in fs if anchor in j)
        for t in fs:
            if t is v:
                continue
            tr = np.setdiff1d(np.arange(len(rows)),np.concatenate([v,t]))
            subsets=(tr,v,t)
            size=np.array([len(j) for j in subsets])
            counts=np.stack([boxes[j].sum(0) for j in subsets])
            n_groups=np.array([len(set(groups[j])) for j in subsets])
            if (counts < 20).any() or (n_groups[1:] < 3).any() or (size[1:] < 130).any():
                continue
            size_error=np.abs(size/len(rows)-target_ratios).sum()
            label_error=np.abs(counts/total[None,:]-target_ratios[:,None]).mean()
            score = 3*size_error+2*label_error
            if best is None or score<best[0]:
                best=(score,seed,subsets)
    if best is None:
        raise ValueError("No source-disjoint allocation with enough classes and groups")
    return best


def prepare(original,dest):
    if (dest/"manifest.json").exists():
        return verify_grouped(dest)
    if dest.exists():
        raise FileExistsError(dest)
    old=verify_prepared(original)
    sets=[json.loads((original/"annotations"/f"rpscoco_{k}.json").read_bytes()) for k in ("train","valid")]
    rows=sorted([im for d in sets for im in d["images"]],key=lambda row:row["id"])
    anns=defaultdict(list)
    for d in sets:
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
    parents=list(range(len(rows)))

    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i

    def merge(i,j):
        a,b=sorted((root(i),root(j)))
        parents[b]=a

    sources={}
    file_hashes={}
    thumb=[]
    for i,row in enumerate(rows):
        key=source_key(row["file_name"])
        f=original/"images"/row["file_name"]
        with f.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").digest()
        merge(i,sources.setdefault(key,i))
        merge(i,file_hashes.setdefault(digest,i))
        with Image.open(f) as photo:
            if photo.size != (row["width"],row["height"]):
                raise ValueError(f"Image dimensions differ: {f.name}")
            thumb.append(np.asarray(photo.convert("L").resize((THUMBNAIL_SIZE,THUMBNAIL_SIZE),Image.Resampling.BICUBIC)))
    images=np.array(thumb)
    flat=np.ascontiguousarray(images.reshape(len(rows),-1),dtype=np.float64)
    flipped=np.ascontiguousarray(images[:,:,::-1].reshape(len(rows),-1),dtype=np.float64)
    pair_blocks=[]
    for i in range(0,len(rows),96):
        values=flat[i:i+96]
        forward=cdist(values,flat,"cityblock")
        backward=cdist(values,flipped,"cityblock")
        a,b=np.where(np.minimum(forward,backward)<=THRESHOLD*THUMBNAIL_SIZE**2)
        pairs=np.column_stack([a+i,b])
        pairs=pairs[pairs[:,0]<pairs[:,1]]
        pair_blocks.append(pairs)
        for a,b in pairs:
            merge(int(a),int(b))
    pairs=np.concatenate(pair_blocks)
    groups=np.array([root(i) for i in range(len(rows))])
    box_counts=np.array([[sum(a["category_id"]==k for a in anns[im["id"]]) for k in CATS.values()] for im in rows])
    labels=box_counts.argmax(axis=1)
    anchor=next(i for i,r in enumerate(rows) if r["file_name"]==EXAMPLE+".jpg")
    _,seed,subsets=best_split(rows,groups,labels,box_counts,anchor)
    membership=np.full(len(rows),-1)
    for k,idx in enumerate(subsets):
        membership[idx]=k
    assert (membership>=0).all()
    cross=int(np.sum(membership[pairs[:,0]]!=membership[pairs[:,1]]))
    assert cross==0
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rps-grouped-",dir=dest.parent) as temporary:
        tmp=Path(temporary)
        (tmp/"annotations").mkdir()
        (tmp/"images").mkdir()
        for im in rows:
            name=im["file_name"]
            shutil.copyfile(original/"images"/name,tmp/"images"/name)
        write_json(tmp/"groups.json",{str(r["id"]):rows[int(groups[i])]["id"] for i,r in enumerate(rows)})
        stats={}
        for split,idx in zip(SPLIT_KEYS,subsets):
            ims=[rows[int(i)] for i in idx]
            labels_co=[dict(a,id=k) for k,a in enumerate((a for im in ims for a in anns[im["id"]]),1)]
            write_json(tmp/"annotations"/f"rpscoco_{split}.json",
                       {"info":{"description":"Original RPS with source-grouped holdout"},
                        "images":ims,"annotations":labels_co,"categories":sets[0]["categories"]})
            counts=Counter(a["category_id"] for a in labels_co)
            stats[split]={"images":len(ims),"source_groups":len(set(groups[idx])),
                          "boxes":{name:counts[k] for name,k in CATS.items()}}
        manifest={"profile":PROFILE,"archive_sha256":SHA,"image_set_sha256":IMAGE_SET_SHA256,
          "split_sha256":hashes(tmp),"group_index_sha256":hashlib.sha256((tmp/"groups.json").read_bytes()).hexdigest(),
          "grouping":"Video/session/filename keys, exact JPEG hashes and connected 32x32 grayscale near matches (flip allowed)",
          "thumbnail_edge":THUMBNAIL_SIZE,"mean_pixel_distance_cutoff_0_to_255":THRESHOLD,"near_match_pairs":len(pairs),
          "cross_split_near_match_pairs":cross,"seed":seed,"source_keys":len(sources),"component_count":len(set(groups)),
          "largest_component_images":int(np.bincount(groups).max()),"splits":stats,
          "validation_example":rows[anchor]["file_name"],"excluded_empty_xml":old["excluded_empty_xml"],
          "clipped_boxes":old["clipped_boxes"],"original_annotation_boxes_retained":int(box_counts.sum())}
        write_json(tmp/"manifest.json",manifest)
        verify_grouped(tmp)
        shutil.move(tmp,dest)
        return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,default=MODULE/"data/rock-paper-scissors-original")
    parser.add_argument("--out",type=Path,default=STRICT_DATA)
    args=parser.parse_args()
    print(json.dumps(prepare(args.original.resolve(),args.out.resolve()),indent=2))
