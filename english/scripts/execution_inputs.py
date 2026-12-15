# Tie a saved run to its notebook and input files so a changed input cannot silently reuse old evidence.
"""Input signatures and safe output paths for the shared notebook runner."""
from hashlib import sha256
from pathlib import Path
import json

GENERATED = {"course-runtime-info", "course-expected-output"}
INPUT_ENV = ("COURSE_SMOKE", "COURSE_EPOCHS", "COURSE_DASHBOARD_TRAINING", "VEHICLE_CHECKPOINT",
             "TRAFFIC_VIDEO", "TRAFFIC_LINE_RATIO", "IMAGE_PATH", "IMAGE_DIR", "CUDA_VISIBLE_DEVICES")
FILE_ENV = ("VEHICLE_CHECKPOINT", "TRAFFIC_VIDEO", "IMAGE_PATH", "IMAGE_DIR")


def local_inventory(path):
    """Notice added, removed and changed data files without rereading large archives."""
    if path.is_file():
        st = path.stat()
        return [(path.name, st.st_size, st.st_mtime_ns)]
    if not path.is_dir():
        return []
    files = []
    for p in sorted(path.rglob("*")):
        rel = p.relative_to(path)
        if any(part.startswith(".") or part.endswith((".cache", ".lock")) for part in rel.parts):
            continue
        if p.is_file():
            st = p.stat()
            files.append((rel.as_posix(), st.st_size, st.st_mtime_ns))
    return files


def execution_signature(nb, *, config, helper_files=(), data_dirs=(), env=None, cwd=None):
    env, cwd = env or {}, cwd or Path.cwd()
    payload = {
        "format": 1,
        "config": config,
        "cells": [(c.get("cell_type"), c.get("source")) for c in nb.cells
                  if not GENERATED.intersection(c.get("metadata", {}).get("tags", []))],
        "env": {key: env.get(key) for key in INPUT_ENV},
        "helpers": [(str(p), sha256(p.read_bytes()).hexdigest()) for p in sorted(set(helper_files))],
        "data": [(str(p), local_inventory(p)) for p in sorted(set(data_dirs))],
        "explicit_inputs": {},
    }
    for key in FILE_ENV:
        if env.get(key):
            p = (cwd/Path(env[key]).expanduser()).resolve()
            payload["explicit_inputs"][key] = local_inventory(p)
            if key == "VEHICLE_CHECKPOINT":
                payload["explicit_inputs"]["vehicle_args"] = local_inventory(p.parent.parent/"args.yaml")
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


# A previous success only counts when the current run has the same inputs.
def can_resume(nb, rows, notebook, run_mode, signature):
    if signature is None:
        return False
    record = nb.get("metadata", {}).get("execution_environment", {})
    if not record.get("completed") or record.get("input_signature") != signature:
        return False
    codes = [c for c in nb.cells if c.get("cell_type") == "code" and c.get("source", "").strip()]
    if not codes or any(c.get("execution_count") is None or any(
        o.get("output_type") == "error" for o in c.get("outputs", [])
    ) for c in codes):
        return False
    return any(row.get("notebook") == notebook and row.get("status") == "passed"
               and row.get("run_mode") == run_mode and row.get("input_signature") == signature
               for row in rows)


def diagnostic_paths(path, course_root, report_group, language):
    course_root = Path(course_root)
    root = course_root/"outputs/notebook-smoke"
    rel = Path(path).relative_to(course_root)
    suffix = "-zh-CN" if language == "zh-CN" else ""
    return root/rel, root/f"{report_group}{suffix}-executed.json"
