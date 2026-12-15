# 给已有模型一张图片，只预测，不改模型权重。
"""Predict one local photo using a trained Ultralytics YOLO11n gesture checkpoint."""
import argparse
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = MODULE/"outputs/ultralytics-yolo11-rps/grouped-192-5ep/train/weights/best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if not args.photo.is_file() or args.photo.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        parser.error("Pass an existing local JPG, PNG or WebP photo")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("Pass an existing local gesture checkpoint (.pt)")
    if args.out.exists() or args.out.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        parser.error("Choose a new output path ending in .jpg or .png")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than zero and at most one")
    import cv2
    from ultralytics import YOLO
    checkpoint = YOLO(str(args.weights.resolve()))
    if checkpoint.task != "detect" or tuple(checkpoint.names.values()) != ("Rock", "Paper", "Scissors"):
        parser.error("Checkpoint must be a Rock/Paper/Scissors detector")
    result = checkpoint.predict(str(args.photo.resolve()), imgsz=192, conf=args.conf,
                                device="cpu", verbose=False)[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), result.plot()):
        raise OSError(f"Could not write {args.out}")
    print(f"Detections at confidence >= {args.conf:.2f}: {len(result.boxes)}")
    for b in result.boxes:
        print(f"{result.names[int(b.cls.item())]}: {b.conf.item():.3f}")
    print(f"Annotated photo: {args.out.resolve()}")


if __name__ == "__main__":
    main()
