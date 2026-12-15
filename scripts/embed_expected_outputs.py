#!/usr/bin/env python3
# 把已经执行得到的输出补到正文附近，让不运行的学员也能对照。
"""把已执行 notebook 的真实输出内嵌回 notebook 本体（clear outputs 后仍可见）。

规则（与课程约定一致）：
- 文字输出 -> 语言对应的标签（中文 `**预期输出：**` / 英文 `**Expected output:**`）+ ```text 逐字摘录；
- 图片输出 -> 导出到模块的平行 assets 目录（<前缀>-1.png、<前缀>-2.png …），markdown 用相对路径引用；
- 生成的 markdown 单元带 `course-expected-output` 标签，可重复执行（先删后建）；
- 图注默认取该代码单元上方最近的 markdown 标题（自动中/英对应），也可在任务表里手写覆盖。

用法（仓库根目录）：
    uv run python scripts/embed_expected_outputs.py                    # 全部任务
    uv run python scripts/embed_expected_outputs.py --module 01-cv-image-classification
"""
from pathlib import Path
import argparse
import base64
import copy
import hashlib
import os
import re

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TAG = "course-expected-output"
FENCE_SAFE = re.compile(r"\n```")
ABS_PATH = re.compile(r"(?:/Users/[^\s'\"]+?|[A-Za-z]:[\\/]+?)(?=deep-learning-lab)")
# 告警行里的 ipykernel 临时文件路径同样是机器相关的绝对路径前缀，按同样的方式折叠。
IPYKERNEL_PATH = re.compile(r"(?:/private)?/(?:var/folders/[^\s'\"`]+?|tmp)/ipykernel_\d+/")
# 彩色终端输出里的 ANSI 控制符在 markdown 里只会变成乱码，摘录时剥掉；文字本身保持逐字。
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

LABELS = {
    "zh": {
        "text": "**预期输出：**",
        "image": "**预期输出（图片）：**",
        "path_note": "（输出里的 `…` 代表运行本 notebook 时所在机器的仓库绝对路径前缀，你在自己机器上执行会看到自己的路径。）",
        "kernel_path_note": "（输出里的 `…` 是 Jupyter 内核本次运行的临时目录，每台机器、每次运行都不同；告警本身可以忽略。）",
        "figure": "第 {n} 张输出图",
    },
    "en": {
        "text": "**Expected output:**",
        "image": "**Expected output (image):**",
        "path_note": "(Inside the quoted output `…` stands for the repository's absolute path prefix "
                     "on the machine that ran the notebook; yours will show your own path.)",
        "kernel_path_note": "(Inside the quoted output `…` is the Jupyter kernel's temporary directory for that "
                            "run, which differs per machine and per run; the warning itself is harmless.)",
        "figure": "Output figure {n}",
    },
}


def fold_paths(text):
    return IPYKERNEL_PATH.sub("…/", ABS_PATH.sub("…/", text))


def heading_caption(cells, index, figure_number, lang):
    """向上找最近的 markdown 标题作为图注；标题里的序号会被去掉。"""
    fallback = LABELS[lang]["figure"].format(n=figure_number)
    for cell in reversed(cells[:index]):
        if cell.cell_type != "markdown":
            continue
        lines = [line.strip() for line in cell.source.splitlines() if line.strip()]
        if not lines:
            continue
        title = lines[0].lstrip("#").strip()
        title = re.sub(r"^\d+(?:\.\d+)*(?:[.、]\s*|\s+)", "", title)
        if not title:
            continue
        return title if lang == "zh" else title
    return fallback


def clean_text(value):
    value = ANSI_ESCAPE.sub("", value)
    if FENCE_SAFE.search(value):
        return value.replace("```", "'''")
    return value


def build_blocks(nb, job):
    """Return the markdown cells to insert, keyed by the code cell index they follow."""
    lang = job["lang"]
    labels = LABELS[lang]
    cells = nb.cells
    blocks = {}
    figure = 0
    used_paths = []
    for index, cell in enumerate(cells):
        if cell.cell_type != "code" or not cell.outputs:
            continue
        text_parts = []
        image_parts = []
        saw_repo_path = saw_kernel_path = False
        for output in cell.outputs:
            kind = output.output_type
            if kind in ("stream", "error"):
                if job.get("stdout_only") and kind == "stream" and output.get("name") == "stderr":
                    continue  # Keep warnings in real cell output, not the selected teaching excerpt.
                raw = "".join(output.text) if kind == "stream" else \
                    "\n".join(output.get("traceback", []))
                if raw.strip():
                    text_parts.append(fold_paths(raw.rstrip()))
                    saw_repo_path = saw_repo_path or bool(ABS_PATH.search(raw))
                    saw_kernel_path = saw_kernel_path or bool(IPYKERNEL_PATH.search(raw))
            elif kind == "execute_result":
                plain = output.get("data", {}).get("text/plain")
                if plain:
                    text_parts.append(fold_paths("".join(plain).rstrip()))
                    saw_repo_path = saw_repo_path or bool(ABS_PATH.search("".join(plain)))
                    saw_kernel_path = saw_kernel_path or bool(IPYKERNEL_PATH.search("".join(plain)))
            elif kind == "display_data":
                png = output.get("data", {}).get("image/png")
                if not png:
                    continue
                figure += 1
                name = f"{job['prefix']}-{figure}.png"
                target = job["assets"] / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(png))
                relative = Path(job["relative_assets"]) / name
                caption = job.get("captions", {}).get(
                    figure, heading_caption(cells, index, figure, lang))
                image_parts.append(f"![{caption}]({relative.as_posix()})\n\n*{caption}*")
                used_paths.append(target)
        body = []
        if text_parts:
            body.append(labels["text"] + "\n\n```text\n" + clean_text("\n".join(text_parts)) + "\n```")
            if saw_repo_path:
                body.append(labels["path_note"])
            if saw_kernel_path:
                body.append(labels["kernel_path_note"])
        for part in image_parts:
            body.append(labels["image"] + "\n\n" + part)
        if body:
            blocks[index] = "\n\n".join(body)
    return blocks, figure


def block_id(job, key, content):
    """内容不变则单元 id 不变：重复内嵌不会在 `git diff` 里留下只换 id 的噪音。"""
    prefix = re.sub(r"[^A-Za-z0-9_-]", "-", job["prefix"])
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-expected-{key}-{digest}"[:64]


def apply_job(job):
    notebook_path = job["notebook"]
    if not notebook_path.is_file():
        return f"跳过（缺少文件）：{notebook_path}"
    nb = nbformat.read(notebook_path, as_version=4)
    nb.cells = [cell for cell in nb.cells if TAG not in cell.get("metadata", {}).get("tags", [])]
    blocks, figures = build_blocks(nb, job)
    rebuilt = []
    for index, cell in enumerate(nb.cells):
        rebuilt.append(cell)
        if index in blocks:
            rebuilt.append(nbformat.v4.new_markdown_cell(
                blocks[index], metadata={"tags": [TAG]}, id=block_id(job, index, blocks[index])))
    nb.cells = rebuilt
    if job.get("intro"):
        intro = job["intro"]
        nb.cells.insert(1, nbformat.v4.new_markdown_cell(intro, metadata={"tags": [TAG]},
                                                         id=block_id(job, "intro", intro)))
    nbformat.write(nb, notebook_path)
    return f"{notebook_path.relative_to(ROOT)}：内嵌 {len(blocks)} 处文字块、{figures} 张图"


# 少数 notebook 的图注/前言是人工撰写的（并且 lesson 报告已按这些图片名引用），
# 在这里登记后由本脚本统一下发；未登记的 notebook 使用「文件名主干 + 最近标题」自动图注。
OVERRIDES = {
    "02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb": {
        "prefix": "yolo11-ultralytics-lesson",
        "captions": {1: "三种手势的实际验证集标注", 2: "同三张图的人工标注、COCO 原模型和微调结果", 3: "同三张图：标注、1 轮、5 轮", 4: "验证集 mAP 与训练轮数"},
    },
    "english/02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb": {
        "prefix": "yolo11-ultralytics-lesson",
        "captions": {1: "Human annotations on three real validation photos", 2: "The same photos: labels, COCO model, and fine-tuned predictions", 3: "The same photos: labels, one epoch, and five epochs", 4: "Validation mAP by epoch"},
    },
    "english/00-ml-classification/notebooks/01_Titanic-Case.ipynb": {
        "intro": "\n".join([
            '> **Code cells with saved results are followed by an "Expected output" cell**: text output is quoted verbatim '
            "and figures are exported to this module's `assets/` directory and referenced by relative path, so "
            "this run stays visible after **Kernel -> Clear All Outputs**.",
            ">",
            "> Model scores, comparisons and ONNX parity are reported in the corresponding cells below.",
            ">",
            "> This notebook is the English mirror of the Chinese master "
            "`00-ml-classification/notebooks/01_Titanic-Case.ipynb`, regenerated by "
            "`scripts/build_english_course.py`; the metrics above match the Chinese side cell for cell. "
            "Run artifacts are generated locally and ignored by Git: `outputs/models/` (pkl/onnx), "
            "`outputs/result/Submission.csv`, `outputs/Submission_SVM_Pipeline.csv`, `outputs/tmp.csv`; the writing cells create the "
            "directories as needed. Put the dataset in `data/titanic/` before running. To refresh this run "
            "(from the repository root, execute first, then embed):",
            "> - `uv run python english/scripts/execute_and_save.py --group ml`",
            "> - `uv run python scripts/embed_expected_outputs.py --module 00-ml-classification`",
        ]),
    },
    "00-ml-classification/notebooks/01_Titanic-Case.ipynb": {
        "intro": "\n".join([
            "> **有实跑结果的代码单元后面附有「预期输出」**：文字输出逐字摘录，图片导出到本目录 `assets/` "
            "并以相对路径引用，因此执行 **Kernel → Clear All Outputs** 之后仍然看得见这次实跑的结果。",
            ">",
            "> 模型得分、调参对照和 ONNX 推理一致性见下方对应单元。",
            ">",
            "> 运行会生成并被 Git 忽略的产物：`outputs/models/`（pkl/onnx）、`outputs/result/Submission.csv`、"
            "`outputs/Submission_SVM_Pipeline.csv`、`outputs/tmp.csv`；写出单元会自动创建目录，运行前须将数据放入 `data/titanic/`。"
            "刷新本实跑（仓库根目录，先执行、再内嵌）：",
            "> - `uv run python english/scripts/execute_and_save.py --group ml --language zh-CN`",
            "> - `uv run python scripts/embed_expected_outputs.py --module 00-ml-classification`",
        ]),
    },
    "03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb": {
        "stdout_only": True,
        "captions": {1: "词向量的二维 PCA 投影", 2: "交换词序后，两个平均向量仍近似相同"},
    },
    "english/03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb": {
        "stdout_only": True,
        "captions": {1: "Two-dimensional PCA projection of word vectors",
                     2: "Reordering the words leaves the mean vectors nearly identical"},
    },
    "03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb": {
        "stdout_only": True,
        "captions": {1: "重训的训练与验证准确率", 2: "交换词序后，LSTM 的评论表示不同",
                     3: "只添加否定词，比较同一模型的两类分数"},
    },
    "english/03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb": {
        "stdout_only": True,
        "captions": {1: "Training and validation accuracy after retraining",
                     2: "The LSTM representations differ after reordering the words",
                     3: "Compare both class scores after adding one negation word"},
    },
    "02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb": {
        "prefix": "vehicle-counting",
        "captions": {
            1: "各划分标注框的类别分布（源划分未重采样）",
            2: "验证集各类别标注裁剪",
            3: "本次训练的曲线",
            4: "test 划分归一化混淆矩阵",
            5: "test 划分预测样例（蓝色 GT，青色预测）",
            6: "两张固定验证图的微调后检测与前后计数",
            7: "跟踪帧与过线（黄线为实际统计线）",
        },
    },
    "english/02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb": {
        "prefix": "vehicle-counting",
        "captions": {
            1: "Class distribution of annotation boxes per split (source splits, no resampling)",
            2: "Annotated validation crops by class",
            3: "Training curves from this run",
            4: "Normalised confusion matrix on the test split",
            5: "Prediction samples on the test split (blue ground truth, cyan predictions)",
            6: "Two validation images with paired counts",
            7: "Tracked frames and actual counting line in yellow",
        },
    },
}


def discover_jobs(module, include_archive=False, include_legacy=False, only=None):
    """自动发现中英两侧的 notebook，按文件名主干生成 assets 前缀。"""
    jobs = []
    for side, lang in ((ROOT, "zh"), (ROOT / "english", "en")):
        module_dir = side / module
        if not module_dir.is_dir():
            continue
        paths = [p for p in sorted(module_dir.rglob("*.ipynb"))
                 if "notebooks" in p.parts and "archive" not in p.parts
                 and ".ipynb_checkpoints" not in p.parts]
        if include_archive:
            # 归档课件与 `execute_and_save.py` / `verify_saved_outputs.py` 口径一致：
            # archive/ 根下的课件参与实跑与内嵌，legacy-notebooks/ 仍是只读历史，不执行也不内嵌。
            paths.extend(sorted(p for p in (module_dir / "archive").rglob("*.ipynb")
                                if (include_legacy or "legacy-notebooks" not in p.parts)
                                and ".ipynb_checkpoints" not in p.parts))
        for path in paths:
            # 与 execute_and_save.py 一致：既接受文件名主干，也接受仓库相对路径片段。
            if only and path.stem not in set(only) \
                    and not any(match in path.relative_to(ROOT).as_posix() for match in only):
                continue
            notebook_root = module_dir / "notebooks"
            prefix = path.stem
            if path.is_relative_to(notebook_root):
                assets = module_dir / "assets"
                if module == "03-nlp-sentiment-analysis":
                    # Keep the existing filenames after flattening the PyTorch lesson directory.
                    prefix = f"pytorch-{prefix}"
            else:
                owner = path.parent
                while owner.name in ("notebooks", "extensions"):
                    owner = owner.parent
                assets = owner / "assets"
            job = {
                "notebook": path,
                "assets": assets,
                "relative_assets": Path(os.path.relpath(assets, path.parent)).as_posix(),
                "prefix": prefix,
                "lang": lang,
            }
            override = OVERRIDES.get(path.relative_to(ROOT).as_posix())
            if override:
                job.update(copy.deepcopy(override))
            jobs.append(job)
    return jobs



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", action="append",
                        help="模块目录名，可重复；默认覆盖三个模块。")
    parser.add_argument("--include-archive", action="store_true",
                        help="一并处理模块 archive/ 根下的课件。")
    parser.add_argument("--include-legacy", action="store_true",
                        help="连同 archive/legacy-notebooks/ 一起内嵌（需配合 --include-archive），"
                             "只用于已经在 env_dl_uv 里实跑复现过的历史课件。")
    parser.add_argument("--notebook", action="append",
                        help="只处理文件名主干匹配的 notebook，可重复。")
    args = parser.parse_args()
    modules = args.module or ["01-cv-image-classification", "02-cv-object-detection",
                              "03-nlp-sentiment-analysis", "00-ml-classification", "00-ml-regression"]
    for module in modules:
        for job in discover_jobs(module, args.include_archive, args.include_legacy, args.notebook):
            print(apply_job(job))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
