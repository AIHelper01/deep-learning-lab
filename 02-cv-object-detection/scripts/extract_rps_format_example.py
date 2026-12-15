# 选定同一张图，展示原标注和转换后的写法。
"""Extract, check and save one real VOC/COCO/YOLO teaching example."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import yaml
from prepare_ultralytics_yolo11_rps import GROUPED, EXPORT, MODULE, read_split, sha, yolo_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--grouped", type=Path, default=GROUPED)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path,
        default=MODULE.parent/"english/reports/yolo11-rps-format-example.json")
    args = parser.parse_args()
    grouped, export = args.grouped, args.export
    manifest = json.loads((grouped/"manifest.json").read_text())
    if sha(args.archive) != manifest["archive_sha256"]:
        raise ValueError("Example archive does not match the original RPS dataset")
    name = manifest["validation_example"]
    stem = Path(name).stem
    with ZipFile(args.archive) as z:
        members = [item for item in z.namelist() if Path(item).name == stem + ".xml"]
        if len(members) != 1:
            raise ValueError(f"Expected one original XML for {name}")
        source = ET.fromstring(z.read(members[0]))
    obj = source.find("object")
    if obj is None or len(source.findall("object")) != 1 or source.findtext("filename") != name:
        raise ValueError("The teaching example must contain one box")
    size, box = source.find("size"), obj.find("bndbox")
    if size is None or box is None:
        raise ValueError("Original image size or bounding box is missing")
    w, h = int(size.findtext("width")), int(size.findtext("height"))
    x1, y1, x2, y2 = (int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
    if sha(grouped/"annotations/rpscoco_valid.json") != manifest["split_sha256"]["valid"]:
        raise ValueError("Validation annotations changed")
    cooked = read_split(grouped, "valid")
    image = next(row for row in cooked["images"] if row["file_name"] == name)
    [ann] = [a for a in cooked["annotations"] if a["image_id"] == image["id"]]
    cat = next(c for c in cooked["categories"] if c["id"] == ann["category_id"])
    if (image["width"], image["height"], ann["bbox"], cat["name"]) != (
        w, h, [x1, y1, x2-x1, y2-y1], obj.findtext("name")
    ):
        raise ValueError("VOC and COCO sample disagree")
    label = Path("labels/val")/(stem+".txt")
    line = (export/label).read_text().strip()
    config = yaml.safe_load((export/"data.yaml").read_text())
    if (line != yolo_line(ann["bbox"], w, h, cat["id"]) or
        config["names"][cat["id"] - 1] != cat["name"]):
        raise ValueError("COCO, YOLO and data.yaml disagree")
    config["path"] = "<dataset-root>"
    excerpt = ET.Element("annotation")
    excerpt.extend([source.find("filename"), size])
    selected = ET.SubElement(excerpt, "object")
    selected.extend([obj.find("name"), box])
    ET.indent(excerpt)
    result = {
        "archive_member": members[0], "archive_sha256": manifest["archive_sha256"],
        "voc_excerpt": ET.tostring(excerpt, encoding="unicode"),
        "coco": {"images": [image],
                 "annotations": [{k: ann[k] for k in ("id", "image_id", "category_id", "bbox")}],
                 "categories": [{"id": cat["id"], "name": cat["name"]}]},
        "yolo_image": str(Path("images/val")/name), "yolo_label": str(label), "yolo_text": line,
        "yaml": yaml.safe_dump(config, sort_keys=False),
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(f"Verified the same original box across formats: {args.out}")


if __name__ == "__main__":
    main()
