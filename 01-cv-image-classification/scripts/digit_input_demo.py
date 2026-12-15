# 把自己的手写数字整理成模型训练时的样子，再读回权重预测。
"""Inference-only demo using the retained lesson 01 LeNet checkpoint."""
import argparse
import ast
import json
from pathlib import Path

from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import transforms

MODULE = Path(__file__).resolve().parents[1]


def preprocess(raw):
    """For one dark digit on a light, plain background; not a general photo parser."""
    ink = ImageOps.invert(raw.convert("L"))
    bbox = ink.point(lambda v: 255 if v >= 32 else 0).getbbox()
    if bbox is None:
        raise ValueError("No dark digit detected on the light background.")
    digit = ink.crop(bbox)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)
    # Upscale small crops as well; keep their aspect ratio.
    scale = 20 / max(digit.size)
    digit = digit.resize(tuple(max(1, round(v * scale)) for v in digit.size),
                         Image.Resampling.LANCZOS)
    centered = Image.new("L", (28, 28))
    centered.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return centered


def load_model(checkpoint):
    # Reuse the notebook definition without running its training cells.
    notebook = MODULE / "notebooks" / "01-lenet-mnist.ipynb"
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "".join(cell["source"]).startswith("class LeNet("):
            node = ast.parse("".join(cell["source"])).body[0]
            break
    else:
        raise RuntimeError("LeNet model definition is missing from lesson 01")
    scope = {"torch": torch, "nn": nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), "exec"), scope)
    model = scope["LeNet"]()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Train lesson 01 first or pass an existing LeNet checkpoint: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MODULE / "assets" / "digit-off-center-1.png")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=MODULE / "outputs" / "lenet-mnist" / "best_model.pt")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    args = parser.parse_args()
    with Image.open(args.input) as source:
        raw = ImageOps.exif_transpose(source).convert("L")
    centered = preprocess(raw)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    x = transform(centered).unsqueeze(0)
    with torch.inference_mode():
        prob = load_model(args.checkpoint)(x).softmax(dim=1).squeeze(0)
    prediction = int(prob.argmax())
    assert x.shape == (1, 1, 28, 28) and torch.isfinite(prob).all()
    print(f"input={raw.width}x{raw.height} tensor={tuple(x.shape)} prediction={prediction} softmax={prob[prediction]:.4f}")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), layout="constrained")
    ax[0].imshow(raw, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("1. Input")
    ax[1].imshow(centered, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax[1].set_title("2. Prepared input (28 × 28)")
    for a in ax[:2]:
        a.set_xticks([])
        a.set_yticks([])
    ax[2].bar(range(10), prob.numpy(), color=["#2563eb" if k == prediction else "#a0abc0" for k in range(10)])
    ax[2].set(xlabel="Digit", ylabel="Softmax score", xticks=range(10), ylim=(0, 1.05),
              title=f"3. Prediction: {prediction} ({prob[prediction]:.1%})")
    if args.lang == "zh":
        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
        ax[0].set_title("1. 输入原图")
        ax[1].set_title("2. 预处理结果（28 × 28）")
        ax[2].set(xlabel="数字", ylabel="模型分数", title=f"3. 预测：{prediction}（{prob[prediction]:.1%}）")
    fig.savefig(args.output, dpi=145)


if __name__ == "__main__":
    main()
