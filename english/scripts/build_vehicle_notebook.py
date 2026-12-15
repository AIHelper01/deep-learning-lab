# Update the vehicle lesson wrapper without changing the upstream model.
"""Compatibility entry point for the common Chinese-to-English notebook builder."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(root / "scripts/build_chinese_course.py"),
                    "--only", "02-yolo26-vehicle-counting", *sys.argv[1:]], check=True)
