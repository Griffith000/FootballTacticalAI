"""Football Tactical AI — train all three YOLO11 models on a Kaggle GPU (pushed with `kaggle kernels push`).

Reads the private dataset `football-tactical-ai-datasets` (players / ball / pitch, Roboflow YOLO exports)
and writes /kaggle/working/football_tactical_ai_models.zip with weights, metrics.json and training plots.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)

import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

assert torch.cuda.is_available(), "No GPU attached"
print("GPU:", torch.cuda.get_device_name(0), flush=True)
DEVICE = 0
MODELS = ["players", "pitch", "ball"]  # ~4.5 h on a T4; drop "ball" for a ~1 h run
WORK = "/kaggle/working"
DATA = f"{WORK}/data"
os.chdir(WORK)


def prepare(name: str) -> str:
    """Copy the dataset to a writable dir and return a data.yaml with absolute paths."""
    dst = f"{DATA}/{name}"
    if not os.path.exists(dst):
        srcs = [p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isdir(p)]
        zips = glob.glob(f"/kaggle/input/**/{name}.zip", recursive=True)
        if srcs:
            shutil.copytree(srcs[0], dst)
        elif zips:
            zipfile.ZipFile(zips[0]).extractall(dst)
        else:
            raise FileNotFoundError(f"dataset folder '{name}' not found under /kaggle/input")
    y = glob.glob(f"{dst}/**/data.yaml", recursive=True)[0]
    root = os.path.dirname(y)
    cfg = yaml.safe_load(open(y))
    cfg["path"] = root
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        cfg[split] = f"{folder}/images" if os.path.isdir(f"{root}/{folder}/images") else cfg.get(split)
    if not cfg.get("test"):
        cfg.pop("test", None)
    out = f"{root}/data_abs.yaml"
    yaml.safe_dump(cfg, open(out, "w"))
    print(name, {k: cfg[k] for k in cfg if k in ("path", "train", "val", "nc", "names", "kpt_shape")}, flush=True)
    return out


os.makedirs("export", exist_ok=True)
METRICS = {}

# 1. players / goalkeepers / referees / ball
if "players" in MODELS:
    d = prepare("players")
    YOLO("yolo11m.pt").train(data=d, imgsz=1280, epochs=80, batch=6, device=DEVICE, patience=20, cos_lr=True,
                             close_mosaic=10, workers=4, project=f"{WORK}/runs", name="players", exist_ok=True)
    det = YOLO(f"{WORK}/runs/players/weights/best.pt")
    m = det.val(data=d, imgsz=1280, device=DEVICE, project=f"{WORK}/runs", name="players_val")
    METRICS["players"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                          "per_class_mAP50": {det.names[int(c)]: float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}}
    shutil.copy(f"{WORK}/runs/players/weights/best.pt", "export/football-player-detection.pt")
    print(json.dumps(METRICS), flush=True)

# 2. ball specialist
if "ball" in MODELS:
    d = prepare("ball")
    YOLO("yolo11m.pt").train(data=d, imgsz=1280, epochs=60, batch=6, device=DEVICE, patience=15, cos_lr=True,
                             workers=4, project=f"{WORK}/runs", name="ball", exist_ok=True)
    m = YOLO(f"{WORK}/runs/ball/weights/best.pt").val(data=d, imgsz=1280, device=DEVICE,
                                                      project=f"{WORK}/runs", name="ball_val")
    METRICS["ball"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    shutil.copy(f"{WORK}/runs/ball/weights/best.pt", "export/football-ball-detection.pt")
    print(json.dumps(METRICS), flush=True)

# 3. pitch keypoints (pose)
if "pitch" in MODELS:
    d = prepare("pitch")
    YOLO("yolo11m-pose.pt").train(data=d, imgsz=640, epochs=150, batch=16, device=DEVICE, mosaic=0.0, fliplr=0.0,
                                  patience=30, workers=4, project=f"{WORK}/runs", name="pitch", exist_ok=True)
    m = YOLO(f"{WORK}/runs/pitch/weights/best.pt").val(data=d, device=DEVICE, project=f"{WORK}/runs", name="pitch_val")
    METRICS["pitch"] = {"pose_mAP50": float(m.pose.map50), "pose_mAP50-95": float(m.pose.map),
                        "box_mAP50": float(m.box.map50)}
    shutil.copy(f"{WORK}/runs/pitch/weights/best.pt", "export/football-pitch-detection.pt")

# 4. package (and drop the copied data so the output stays small)
json.dump(METRICS, open("export/metrics.json", "w"), indent=2)
for run in ["players", "ball", "pitch"]:
    for f in ["results.png", "results.csv", "confusion_matrix_normalized.png", "BoxPR_curve.png",
              "PosePR_curve.png", "val_batch0_pred.jpg", "val_batch0_labels.jpg"]:
        if os.path.exists(f"{WORK}/runs/{run}/{f}"):
            shutil.copy(f"{WORK}/runs/{run}/{f}", f"export/{run}_{f}")
shutil.make_archive("football_tactical_ai_models", "zip", "export")
shutil.rmtree(DATA, ignore_errors=True)
print(json.dumps(METRICS, indent=2))
print("DONE", flush=True)
