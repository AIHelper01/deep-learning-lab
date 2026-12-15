# 训练前先核对数据来源，再记录本次使用的设备和模型。
"""Run original PaddleYOLO YOLO11-s on the prepared RPS dataset."""
import argparse
import hashlib
import math
import json
import os
import re
import runpy
from pathlib import Path
import subprocess
import sys

import yaml

from prepare_original_rps import SPLIT_SHA256, IMAGE_SET_SHA256, verify_prepared
from prepare_grouped_rps import PROFILE as GROUPED_PROFILE, verify_grouped

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "outputs/paddle-yolo11-original"
OFFICIAL_WEIGHTS = "53d24eb97f1fcb20acda0f265e3949423f8f46209c465ea7c2860fc8f953fa7a"
SOURCE_COMMIT = "d33257e0b91566006807094a7ea7c09a0a5491be"


def verify_source(source):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_COMMIT:
        raise ValueError(f"Unexpected PaddleYOLO revision: {revision}")



def cpu_train_worker():
    # CPU transfer-learning preset: keep the first feature-extraction stages fixed.
    # The pinned Paddle CPU runtime produced non-finite stem gradients in unfrozen runs.
    import paddle
    from ppdet.modeling.backbones.yolo11_csp_darknet import YOLO11CSPDarkNet

    backbone = YOLO11CSPDarkNet
    original_init, original_forward = backbone.__init__, backbone.forward
    from functools import wraps

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for block in (self.stem, self.csp_dark_blocks[0]):
            for weight in block.parameters():
                weight.stop_gradient = True

    def forward(self, inputs):
        self.stem.eval()
        self.csp_dark_blocks[0].eval()
        return original_forward(self, inputs)

    backbone.__init__, backbone.forward = initialize, forward
    original_step = paddle.optimizer.Momentum.step

    @wraps(original_step)
    def checked_step(self, *args, **kwargs):
        gradients = [p.grad for p in self._parameter_list if p.grad is not None]
        checks = [paddle.all(paddle.isfinite(grad)) for grad in gradients]
        if not checks or not bool(paddle.stack(checks).all().item()):
            raise RuntimeError("Absent or non-finite gradients before optimizer step")
        return original_step(self, *args, **kwargs)

    paddle.optimizer.Momentum.step = checked_step
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LAB / "source")
    parser.add_argument("--weights", type=Path, default=LAB / "yolo11_s_600e_coco.pdparams")
    parser.add_argument("--data", type=Path, default=ROOT / "data/rock-paper-scissors-original")
    parser.add_argument("--deps", type=Path, default=ROOT / "outputs/paddle-ppyoloe/deps")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=("original","grouped"), default="original")
    parser.add_argument("--split", choices=("train", "smoke"), default="train")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    if a.epochs < 1 or a.size < 64 or a.size % 32 or a.batch < 2 or a.threads < 1:
        parser.error("epochs >= 1, size >= 64 (multiple of 32), batch >= 2, threads >= 1")
    source, weights, data, out, deps = [p.resolve() for p in (a.source, a.weights, a.data, a.run_dir, a.deps)]
    train_anno = f"annotations/rpscoco_{a.split}.json"
    valid_anno = "annotations/rpscoco_valid.json"
    base = source / "configs/yolo11/yolo11_s_600e_coco.yml"
    command = source / "tools/train.py"
    for p in (base, weights, command, data/"manifest.json", data/train_anno, data/valid_anno):
        if not p.is_file():
            parser.error(f"Missing input: {p}")
    if a.profile == "grouped" and a.split != "train":
        parser.error("The grouped profile trains only on its sealed train split")
    provenance = verify_grouped(data) if a.profile == "grouped" else verify_prepared(data)
    split_hashes = provenance.get("split_sha256", SPLIT_SHA256)
    verify_source(source)
    with weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != OFFICIAL_WEIGHTS:
            parser.error("The pretrained file does not match the official YOLO11-s COCO checksum.")
    n_images = len(json.loads((data/train_anno).read_text())["images"])
    if n_images < 2:
        parser.error("At least two training images are required")
    size = [a.size, a.size]
    out.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = out/"weights"
    lr = 0.0002
    # Replace the production 600-epoch schedule with a preset for short CPU runs.
    warmup = max(1, round(0.3 * (math.ceil(n_images / a.batch))))
    normalize = {"NormalizeImage": {"mean": [0.,0.,0.], "std": [1.,1.,1.], "norm_type": "none"}}
    common = {"dataset_dir": str(data), "image_dir": "images", "allow_empty": False}
    conf = {
      "_BASE_":[str(base)], "pretrain_weights": str(weights), "num_classes":3, "use_gpu":False,
      "norm_type":"bn", "worker_num":0, "epoch":a.epochs, "log_iter":10, "snapshot_epoch":a.epochs,
      "save_dir":str(checkpoint_dir), "weights":str(checkpoint_dir/"rps_yolo11s"/"model_final.pdparams"),
      "LearningRate":{"base_lr":lr},
      "TrainDataset":dict(common, anno_path=train_anno, refine_bbox=False),
      "EvalDataset":dict(common, anno_path=valid_anno),
      "TestDataset":{"anno_path":str(data/valid_anno)},
      "TrainReader":{"sample_transforms":[{"Decode":{}},{"MosaicPerspective":{"mosaic_prob":0.0,"boxes_normed":False,"target_size":size}},{"RandomHSV":{"hgain":0.015,"sgain":0.7,"vgain":0.4}},{"RandomFlip":{}}],
                     "batch_size":a.batch,"mosaic_epoch":0,"use_shared_memory":False,"drop_last":False},
      "EvalReader":{"sample_transforms":[{"Decode":{}},{"YOLOv5KeepRatioResize":{"target_size":size,"batch_shapes":True,"size_divisor":32,"extra_pad_ratio":0.5}},
                                        {"LetterResize":{"scale":size,"pad_val":114,"allow_scale_up":False}},normalize,{"Permute":{}}]},
      "TestReader":{"inputs_def":{"image_shape":[3,*size]},"sample_transforms":[{"Decode":{}},{"Resize":{"target_size":size,"keep_ratio":True,"interp":1}},{"Pad":{"size":size,"fill_value":[114.,114.,114.]}},normalize,{"Permute":{}}]},
    }
    # Keep upstream tagged scheduler objects (not plain YAML dictionaries).
    conf["LearningRate"]["schedulers"] = ["DECAY_TAG", "WARMUP_TAG"]
    config = out/"rps_yolo11s.yml"
    config.write_text(yaml.safe_dump(conf, sort_keys=False).replace(
        "- DECAY_TAG", f"- !CosineDecay {{max_epochs: {a.epochs}, min_lr_ratio: 0.05}}").replace(
        "- WARMUP_TAG", f"- !LinearWarmup {{start_factor: 0.1, steps: {warmup}}}"), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(deps),str(source),os.environ.get("PYTHONPATH","")]),
               OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    params = [sys.executable,str(Path(__file__).resolve()),"--cpu-train-worker",str(command),"-c",str(config),"--eval","--enable_ce","True"]
    (out/"run.json").write_text(json.dumps({"train":a.split, "epochs":a.epochs, "imgsz":a.size, "batch":a.batch, "train_images":n_images, "warmup_steps":warmup, "device":"CPU", "frozen":"stem and first CSP stage", "dataset_manifest":str(data/"manifest.json"), "dataset_archive_sha256":provenance["archive_sha256"],
         "split_sha256":split_hashes, "image_set_sha256":IMAGE_SET_SHA256, "source_commit":SOURCE_COMMIT,
         "data_profile": GROUPED_PROFILE if a.profile == "grouped" else "original-classroom"},indent=2))
    with (out/"train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(params, cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if re.search(r"\bloss: (?:nan|[+-]?inf)\b", line, re.I):
                proc.terminate()
                proc.wait()
                raise RuntimeError("Non-finite training loss. Do not use this run.")
        sys.exit(proc.wait())


if __name__ == "__main__":
    cpu_train_worker() if sys.argv[1:2] == ["--cpu-train-worker"] else main()
