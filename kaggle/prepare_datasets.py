"""Download the three Roboflow Universe datasets and publish them as one PRIVATE Kaggle dataset.

The Roboflow key is read from the ROBOFLOW_API_KEY environment variable (or, on Windows, the
user environment in the registry, so a fresh `setx` works without restarting). It is never printed.

    python kaggle/prepare_datasets.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "kaggle" / "_upload"
SLUG = "football-tactical-ai-datasets"
DATASETS = {  # folder: (project, version, export format)
    "players": ("football-players-detection-3zvbc", 10, "yolov11"),
    "ball": ("football-ball-detection-rejhg", 2, "yolov11"),
    "pitch": ("football-field-detection-f07vi", 12, "yolov8"),
}


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "ROBOFLOW_API_KEY")[0]
        except OSError:
            pass
    if not key:
        sys.exit("ROBOFLOW_API_KEY is not set (run: setx ROBOFLOW_API_KEY \"<your key>\")")
    return key


def kaggle_user() -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()  # works with ~/.kaggle/access_token or the legacy kaggle.json
    return api.config_values["username"]


def main():
    from roboflow import Roboflow

    ws = Roboflow(api_key=api_key()).workspace("roboflow-jvuqo")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    for name, (project, version, fmt) in DATASETS.items():
        ds = ws.project(project).version(version).download(fmt, location=str(WORK / name), overwrite=True)
        n = sum(1 for _ in (WORK / name).rglob("*.jpg"))
        print(f"{name}: {n} images from {project} v{version}")

    user = kaggle_user()
    (WORK / "dataset-metadata.json").write_text(json.dumps({
        "title": "Football Tactical AI datasets",
        "id": f"{user}/{SLUG}",
        "licenses": [{"name": "CC-BY-4.0"}],
    }, indent=2))
    kaggle = str(Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle"))
    exists = subprocess.run([kaggle, "datasets", "status", f"{user}/{SLUG}"], capture_output=True, text=True)
    if exists.returncode == 0 and "ready" in exists.stdout.lower():
        cmd = [kaggle, "datasets", "version", "-p", str(WORK), "-m", "update", "--dir-mode", "zip"]
    else:
        cmd = [kaggle, "datasets", "create", "-p", str(WORK), "--dir-mode", "zip"]  # private by default
    subprocess.run(cmd, check=True)
    print(f"uploaded -> kaggle.com/datasets/{user}/{SLUG} (private)")


if __name__ == "__main__":
    main()
