# 保留原始数据拆分；导入前后都核对图片和标注，便于复现。
"""Prepare the original RPS VOC archive for PaddleYOLO without modifying it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SHA = "a64a1ee10c96eddc62a61f86dd01f04ae2d50c33c7653294adf0228057cd63d1"
CATS = {"Rock": 1, "Paper": 2, "Scissors": 3}
EXAMPLE = "Photo-on-2-16-22-at-10-19-AM-9_jpg.rf.79e2cf3a561a19b33a74e9ea9477df76"
SEED = 42
SPLIT_SHA256 = {
    "train": "7e20219198a73666cbdb41f0fbb32656e60abad0aefbff2fcdc3f32326417a49",
    "valid": "f7bcc82b32d7aeb616ad7642728ef4e3148323fcb2c95d951a82630220bf278b",
    "smoke": "657b1276b699d8868019742f5363e357e0bd2e92cc1a3d62c5d6547b8cb7e85b",
}
IMAGE_SET_SHA256 = "750309a951a3d2be35358136b33a9c38b0e7a530c463c7f2e480779b9ed01a73"


def verify_prepared(dest):
    manifest = json.loads((dest / "manifest.json").read_bytes())
    if manifest.get("archive_sha256") != SHA:
        raise ValueError("Unexpected source archive in the manifest")
    names = set()
    for split, expected in SPLIT_SHA256.items():
        blob = (dest / "annotations" / f"rpscoco_{split}.json").read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Changed {split} annotations; prepare a clean dataset")
        images = json.loads(blob)["images"]
        if manifest["splits"][split]["images"] != len(images):
            raise ValueError(f"Unexpected {split} count in manifest")
        names.update(row["file_name"] for row in images)
    if manifest.get("validation_example") != EXAMPLE + ".jpg":
        raise ValueError("Unexpected validation example")
    if {f.name for f in (dest / "images").glob("*.jpg")} != names:
        raise ValueError("Staged image inventory does not match annotations")
    combined = hashlib.sha256()
    for name in sorted(names):
        with (dest / "images" / name).open("rb") as image:
            combined.update(name.encode() + b"\0" + hashlib.file_digest(image, "sha256").digest())
    if combined.hexdigest() != IMAGE_SET_SHA256:
        raise ValueError("Staged image bytes do not match the original archive")
    return manifest


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(archive, dest):
    with archive.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    if digest != SHA:
        raise ValueError(f"Unexpected archive SHA-256: {digest}")
    if (dest / "manifest.json").exists():
        return verify_prepared(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rps-prep-", dir=dest.parent) as temporary:
        temp = Path(temporary)
        (temp / "images").mkdir()
        (temp / "annotations").mkdir()
        rows, empty, clipped = [], 0, 0
        with ZipFile(archive) as z:
            images, xmls = {}, {}
            for item in z.infolist():
                f = PurePosixPath(item.filename)
                if item.is_dir():
                    continue
                table = {("images", ".jpg"): images, ("annotations", ".xml"): xmls}.get((f.parent.name, f.suffix))
                if f.parts[0] != "Rock-Paper-Scissors" or len(f.parts) != 3 or table is None or f.stem in table:
                    raise ValueError(f"Unexpected ZIP entry: {item.filename}")
                table[f.stem] = item
            if images.keys() != xmls.keys():
                raise ValueError("Images and annotations are not one-to-one")
            for image_id, stem in enumerate(sorted(images), 1):
                e = ET.fromstring(z.read(xmls[stem]))
                width, height = [int(e.findtext("size/" + k)) for k in ("width", "height")]
                if not (width > 0 and height > 0):
                    raise ValueError(f"Invalid image dimensions: {stem}")
                objects = []
                for o in e.findall("object"):
                    category_id = CATS[o.findtext("name")]
                    raw = tuple(int(o.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                    l, t, r, b = raw
                    l, t, r, b = max(0, l), max(0, t), min(width, r), min(height, b)
                    clipped += raw != (l, t, r, b)
                    if not (l < r and t < b):
                        raise ValueError(f"Degenerate bounding box: {stem} {raw}")
                    objects.append({"image_id": image_id, "category_id": category_id, "bbox": [l,t,r-l,b-t], "area": (r-l)*(b-t), "iscrowd": 0})
                if not objects:
                    empty += 1
                    continue
                blob = z.read(images[stem])
                name = stem + ".jpg"
                (temp / "images" / name).write_bytes(blob)
                rows.append((stem, hashlib.sha256(blob).digest(), {"id": image_id, "file_name": name, "width": width, "height": height}, objects))
        # Group exact image duplicates and exports sharing the same original filename.
        parents = list(range(len(rows)))
        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        seen = {}
        for i, (stem, image_hash, _, _) in enumerate(rows):
            source = re.sub(r"\.rf\.[0-9a-f]{32}$", "", stem, flags=re.I).casefold()
            for token in (source, image_hash):
                parents[root(i)] = root(seen.setdefault(token, i))
        groups = np.array([root(i) for i in range(len(rows))])
        targets = np.array([Counter(a["category_id"] for a in row[3]).most_common(1)[0][0] for row in rows])
        anchor = next(i for i, row in enumerate(rows) if row[0] == EXAMPLE)
        folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        train, valid = next((t,v) for t,v in folds.split(np.zeros(len(rows)), targets, groups) if anchor in v)
        assert not (set(groups[train]) & set(groups[valid]))
        rng = np.random.default_rng(SEED)
        smoke = np.sort(np.concatenate([rng.choice(train[targets[train]==k], 64, replace=False) for k in CATS.values()]))
        splits = {}
        for split, idx in (("train", train), ("valid", valid), ("smoke", smoke)):
            anns = [dict(a, id=j) for j,a in enumerate((a for i in idx for a in rows[i][3]),1)]
            categories = [{"id": k, "name": name} for name,k in CATS.items()]
            write_json(temp / "annotations" / f"rpscoco_{split}.json",
                       {"info": {"description": "Local RPS VOC conversion"}, "images": [rows[i][2] for i in idx], "annotations": anns, "categories": categories})
            stats = Counter(a["category_id"] for a in anns)
            splits[split] = {"images": len(idx), "source_groups": len(set(groups[idx])), "boxes": {n:stats[k] for n,k in CATS.items()}}
        report = {"archive_sha256": digest, "images_in_archive": len(images), "excluded_empty_xml": empty, "clipped_boxes": clipped, "seed": SEED,
                  "grouping": "Roboflow suffix stripped and exact JPEG SHA-256; anchor group assigned to validation",
                  "historical_split": False, "splits": splits, "validation_example": rows[anchor][2]["file_name"]}
        write_json(temp / "manifest.json", report)
        verify_prepared(temp)
        if dest.exists():
            dest.rmdir()
        shutil.move(temp, dest)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/rock-paper-scissors-original")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.out.resolve()), indent=2))
