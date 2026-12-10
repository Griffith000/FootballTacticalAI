"""Generates notebooks/train_models_kaggle.ipynb (run: python notebooks/make_notebook.py)."""
import json
from pathlib import Path

cells = [
    ("md", """# ⚽ Football Tactical AI — Model Training (Kaggle / Colab GPU)

Fine-tunes the three **Ultralytics YOLO11** models used by the pipeline:

| Output weights | Task | Base | Dataset (Roboflow Universe) |
|---|---|---|---|
| `football-player-detection.pt` | detect: ball, goalkeeper, player, referee | `yolo11m.pt` @1280 | `roboflow-jvuqo/football-players-detection-3zvbc` v10 |
| `football-ball-detection.pt` | detect: ball (small-object specialist) | `yolo11m.pt` @1280 | `roboflow-jvuqo/football-ball-detection-rejhg` v2 |
| `football-pitch-detection.pt` | pose: 32 pitch keypoints | `yolo11m-pose.pt` @640 | `roboflow-jvuqo/football-field-detection-f07vi` v12 |

**Kaggle setup (once):**
1. *Settings → Accelerator → GPU T4 x2* (one GPU is used) and *Settings → Internet → On* (needs a phone-verified account).
2. *Add-ons → Secrets → Add secret*: label `ROBOFLOW_API_KEY`, value = your Roboflow API key. Tick it so it is attached to this notebook.
3. *Save Version → Save & Run All (Commit)* — runs in the background (~2–3 h), you can close the browser.
4. When done: open the version → *Output* → download **`football_tactical_ai_models.zip`**."""),
    ("code", "!pip install -q -U ultralytics roboflow\nimport ultralytics; ultralytics.checks()"),
    ("code", """import os, shutil, json
try:  # Kaggle
    from kaggle_secrets import UserSecretsClient
    API_KEY = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
except Exception:  # Colab
    from google.colab import userdata
    API_KEY = userdata.get("ROBOFLOW_API_KEY")

import torch
assert torch.cuda.is_available(), "No GPU! Turn on the GPU accelerator in the notebook settings."
DEVICE = 0  # single GPU: multi-GPU DDP is unreliable inside notebooks
print("GPU:", torch.cuda.get_device_name(0))

from roboflow import Roboflow
from ultralytics import YOLO
rf = Roboflow(api_key=API_KEY)
ws = rf.workspace("roboflow-jvuqo")
os.makedirs("export", exist_ok=True)
METRICS = {}"""),

    ("md", "## 1. Player / goalkeeper / referee / ball detector"),
    ("code", """players_ds = ws.project("football-players-detection-3zvbc").version(10).download("yolov11")
YOLO("yolo11m.pt").train(
    data=f"{players_ds.location}/data.yaml", imgsz=1280, epochs=80, batch=6, device=DEVICE,
    patience=20, cos_lr=True, close_mosaic=10, workers=4,
    project="runs", name="players", exist_ok=True, plots=True,
)"""),
    ("code", """det = YOLO("runs/players/weights/best.pt")
m = det.val(data=f"{players_ds.location}/data.yaml", imgsz=1280, device=DEVICE, project="runs", name="players_val")
METRICS["players"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                      "per_class_mAP50": {det.names[int(c)]: float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}}
print(json.dumps(METRICS["players"], indent=2))
shutil.copy("runs/players/weights/best.pt", "export/football-player-detection.pt")"""),

    ("md", "## 2. Ball detector (small-object specialist)"),
    ("code", """ball_ds = ws.project("football-ball-detection-rejhg").version(2).download("yolov11")
YOLO("yolo11m.pt").train(
    data=f"{ball_ds.location}/data.yaml", imgsz=1280, epochs=60, batch=6, device=DEVICE,
    patience=15, cos_lr=True, workers=4,
    project="runs", name="ball", exist_ok=True, plots=True,
)"""),
    ("code", """ball = YOLO("runs/ball/weights/best.pt")
m = ball.val(data=f"{ball_ds.location}/data.yaml", imgsz=1280, device=DEVICE, project="runs", name="ball_val")
METRICS["ball"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
print(METRICS["ball"])
shutil.copy("runs/ball/weights/best.pt", "export/football-ball-detection.pt")"""),

    ("md", "## 3. Pitch keypoint (pose) model"),
    ("code", """pitch_ds = ws.project("football-field-detection-f07vi").version(12).download("yolov8")
YOLO("yolo11m-pose.pt").train(
    data=f"{pitch_ds.location}/data.yaml", imgsz=640, epochs=150, batch=16, device=DEVICE,
    mosaic=0.0, fliplr=0.0,   # keypoint indices are not left/right symmetric
    patience=30, workers=4, project="runs", name="pitch", exist_ok=True, plots=True,
)"""),
    ("code", """pose = YOLO("runs/pitch/weights/best.pt")
m = pose.val(data=f"{pitch_ds.location}/data.yaml", device=DEVICE, project="runs", name="pitch_val")
METRICS["pitch"] = {"pose_mAP50": float(m.pose.map50), "pose_mAP50-95": float(m.pose.map),
                    "box_mAP50": float(m.box.map50)}
print(METRICS["pitch"])
shutil.copy("runs/pitch/weights/best.pt", "export/football-pitch-detection.pt")"""),

    ("md", "## 4. Package weights, metrics and training plots"),
    ("code", """json.dump(METRICS, open("export/metrics.json", "w"), indent=2)
for run in ["players", "ball", "pitch"]:
    for f in ["results.png", "results.csv", "confusion_matrix_normalized.png", "BoxPR_curve.png",
              "PosePR_curve.png", "val_batch0_pred.jpg", "val_batch0_labels.jpg"]:
        if os.path.exists(f"runs/{run}/{f}"):
            shutil.copy(f"runs/{run}/{f}", f"export/{run}_{f}")
shutil.make_archive("football_tactical_ai_models", "zip", "export")
print(json.dumps(METRICS, indent=2))
print("Download football_tactical_ai_models.zip from the Output tab.")"""),
]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src} if kind == "md"
        else {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
        for kind, src in cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("train_models_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
