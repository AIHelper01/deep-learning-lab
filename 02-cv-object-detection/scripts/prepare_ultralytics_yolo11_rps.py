# 保持已有的数据划分，只把框坐标转换成 YOLO 能读的格式。
"""Convert the verified original RPS COCO splits to YOLO labels without regrouping."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import yaml
from prepare_grouped_rps import verify_grouped

MODULE = Path(__file__).resolve().parents[1]
GROUPED = MODULE / "data/rock-paper-scissors-grouped"
EXPORT = MODULE / "data/rock-paper-scissors-ultralytics"
NAMES = ("Rock", "Paper", "Scissors")
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_split(grouped, split):
    return json.loads((grouped / "annotations" / f"rpscoco_{split}.json").read_bytes())


# YOLO 用框中心和宽高除以图片宽高，不直接存像素坐标。
def yolo_line(box, w, h, category_id):
    x, y, dx, dy = box
    if category_id not in (1, 2, 3) or not (0 <= x < x + dx <= w and 0 <= y < y + dy <= h):
        raise ValueError(f"Invalid source label: {category_id}, {box}, {w}x{h}")
    values = ((x + dx / 2) / w, (y + dy / 2) / h, dx / w, dy / h)
    return f"{category_id - 1} " + " ".join(f"{v:.9f}" for v in values)


def prepare(grouped, export):
    manifest = verify_grouped(grouped)
    export.parent.mkdir(parents=True, exist_ok=True)
    expected_yaml = {"path": str(export), **{k: f"images/{k}" for k in SPLITS.values()},
                     "names": dict(enumerate(NAMES))}
    def convert(target, create):
        for source_split, dest_split in SPLITS.items():
            obj = read_split(grouped, source_split)
            annotations = defaultdict(list)
            for row in obj["annotations"]:
                annotations[row["image_id"]].append(row)
            imgs, labels = target/"images"/dest_split, target/"labels"/dest_split
            if create:
                imgs.mkdir(parents=True)
                labels.mkdir(parents=True)
            if (not create and
                ({p.name for p in imgs.glob("*.jpg")} != {i["file_name"] for i in obj["images"]} or
                 {p.name for p in labels.glob("*.txt")} != {Path(i["file_name"]).stem + ".txt" for i in obj["images"]})):
                raise ValueError(f"Export inventory changed: {dest_split}")
            if len({Path(i["file_name"]).stem for i in obj["images"]}) != len(obj["images"]):
                raise ValueError(f"Duplicate stems in {source_split}")
            counts = Counter()
            for row in obj["images"]:
                name = row["file_name"]
                src, dst = grouped/"images"/name, imgs/name
                txt = labels/(Path(name).stem + ".txt")
                records = annotations.pop(row["id"], [])
                if not records or Path(name).name != name:
                    raise ValueError(f"Missing annotation or invalid file name for {name}")
                with Image.open(src) as im:
                    if im.size != (row["width"], row["height"]) or im.getexif().get(274, 1) != 1:
                        raise ValueError(f"Image dimensions or EXIF orientation differ for {name}")
                data = "\n".join(yolo_line(a["bbox"], row["width"], row["height"], a["category_id"])
                                 for a in records) + "\n"
                counts.update(NAMES[a["category_id"] - 1] for a in records)
                if create:
                    shutil.copyfile(src, dst)
                    txt.write_text(data, encoding="utf-8")
                if src.stat().st_size != dst.stat().st_size or sha(src) != sha(dst) or txt.read_text() != data:
                    raise ValueError(f"Export mismatch: {name}")
            if annotations or counts != manifest["splits"][source_split]["boxes"]:
                raise ValueError(f"Label inventory mismatch: {source_split}")
            print(f"{dest_split}: {len(obj['images']):,} images, {sum(counts.values()):,} boxes", flush=True)
    if not export.exists():
        with tempfile.TemporaryDirectory(dir=export.parent) as scratch:
            target = Path(scratch) / "export"
            convert(target, True)
            (target/"data.yaml").write_text(yaml.safe_dump(expected_yaml, sort_keys=False))
            (target/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
            target.rename(export)
    else:
        if yaml.safe_load((export/"data.yaml").read_text()) != expected_yaml or json.loads((export/"manifest.json").read_text()) != manifest:
            raise ValueError("Existing export config does not match the original grouped archive")
        convert(export, False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped", type=Path, default=GROUPED)
    parser.add_argument("--export", type=Path, default=EXPORT)
    args = parser.parse_args()
    prepare(args.grouped.resolve(), args.export.resolve())
    print(f"Dataset ready: {args.export.resolve() / 'data.yaml'}")


if __name__ == "__main__":
    main()
