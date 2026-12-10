"""Pass 1 — run the YOLO models + ByteTrack over a video and cache the raw results.

Model inference is the slow part on CPU, so everything the renderer needs is stored in a
pickle. The renderer (pass 2) can then be re-run in seconds while tuning the visuals.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from . import config as C

ROOT = Path(__file__).resolve().parents[1]
BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3


def jersey_feature(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Mean CIELAB colour of the shirt region, with grass pixels masked out."""
    x1, y1, x2, y2 = xyxy.astype(int)
    h, w = y2 - y1, x2 - x1
    crop = frame[max(y1 + int(C.JERSEY_TOP * h), 0): max(y1 + int(C.JERSEY_BOTTOM * h), 0),
                 max(x1 + int(C.JERSEY_SIDE * w), 0): max(x2 - int(C.JERSEY_SIDE * w), 0)]
    if crop.size == 0:
        return np.full(3, np.nan, np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] > C.GRASS_HUE[0]) & (hsv[..., 0] < C.GRASS_HUE[1])
             & (hsv[..., 1] > C.GRASS_MIN_SAT) & (hsv[..., 2] > C.GRASS_MIN_VAL))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = ~grass.reshape(-1)
    if keep.sum() < C.JERSEY_MIN_PIXELS:
        keep[:] = True
    return lab[keep].mean(axis=0)


def run_inference(video: str | Path, cache: str | Path, player_model: str, pitch_model: str,
                  ball_model: str | None = None, start: int = 0, max_frames: int | None = None,
                  player_imgsz: int = C.PLAYER_IMGSZ, tracker_cfg: str | Path = ROOT / "configs/bytetrack.yaml") -> dict:
    info = sv.VideoInfo.from_video_path(str(video))
    end = info.total_frames if max_frames is None else min(info.total_frames, start + max_frames)

    players = YOLO(player_model)
    pitch = YOLO(pitch_model)
    ball_det = YOLO(ball_model) if ball_model else None
    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(tracker_cfg)))

    frames_out = []
    t0 = time.time()
    gen = sv.get_video_frames_generator(str(video), start=start, end=end)
    for frame in tqdm(gen, total=end - start, desc="inference"):
        res = players(frame, imgsz=player_imgsz, conf=C.PLAYER_CONF, agnostic_nms=True, verbose=False)[0]
        boxes = res.boxes.cpu().numpy()
        det = sv.Detections.from_ultralytics(res)

        # --- ball: best player-model ball box, otherwise fall back to the dedicated ball model
        balls = det[(det.class_id == BALL) & (det.confidence >= C.BALL_CONF)]
        ball_xyxy, ball_conf = None, 0.0
        if len(balls):
            i = int(np.argmax(balls.confidence))
            ball_xyxy, ball_conf = balls.xyxy[i], float(balls.confidence[i])
        elif ball_det is not None:
            b = sv.Detections.from_ultralytics(ball_det(frame, imgsz=C.BALL_MODEL_IMGSZ, conf=C.BALL_MODEL_CONF, verbose=False)[0])
            if len(b):
                i = int(np.argmax(b.confidence))
                ball_xyxy, ball_conf = b.xyxy[i], float(b.confidence[i])

        # --- people: Ultralytics ByteTrack (rows: x1, y1, x2, y2, track_id, score, cls, idx)
        people = boxes[boxes.cls != BALL]
        tracks = tracker.update(people, frame) if len(people) else np.zeros((0, 8), np.float32)
        tracks = np.asarray(tracks, np.float32).reshape(-1, 8)
        idx = tracks[:, 7].astype(int)
        xyxy = people.xyxy[idx] if len(idx) else np.zeros((0, 4), np.float32)  # raw boxes, not Kalman
        feats = np.stack([jersey_feature(frame, b) for b in xyxy]) if len(xyxy) else np.zeros((0, 3))

        # --- pitch keypoints
        kp = pitch(frame, conf=C.PITCH_CONF, verbose=False)[0].keypoints
        if kp is not None and kp.xy.shape[0] > 0:
            kp_xy, kp_conf = kp.xy[0].cpu().numpy(), kp.conf[0].cpu().numpy()
        else:
            kp_xy, kp_conf = np.zeros((32, 2), np.float32), np.zeros(32, np.float32)

        frames_out.append(dict(
            xyxy=xyxy.astype(np.float32), conf=tracks[:, 5].astype(np.float32),
            cls=tracks[:, 6].astype(np.int16), tid=tracks[:, 4].astype(np.int32),
            feat=feats.astype(np.float32), kp_xy=kp_xy, kp_conf=kp_conf,
            ball=None if ball_xyxy is None else np.asarray(ball_xyxy, np.float32), ball_conf=ball_conf,
        ))

    data = dict(video=str(video), fps=info.fps, width=info.width, height=info.height,
                start=start, frames=frames_out, seconds=time.time() - t0)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(data, f)
    return data
