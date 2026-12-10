"""Pass 2a — turn cached detections into match understanding.

* team assignment   : KMeans on jersey colours + per-track majority vote
* pitch projection  : per-frame homography from detected pitch keypoints (smoothed)
* ball trajectory   : outlier rejection + interpolation of missed frames
* statistics        : speed, distance covered, ball possession
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config as C
from .infer import GOALKEEPER, PLAYER, REFEREE
from .pitch import PITCH

TEAM_A, TEAM_B, REF = 0, 1, 2


@dataclass
class MatchAnalysis:
    fps: float
    n: int
    homographies: list                       # per frame 3x3 (frame px -> pitch cm) or None
    track_role: dict                          # tid -> TEAM_A / TEAM_B / REF
    track_class: dict                         # tid -> majority class id
    ball_px: np.ndarray                       # (n, 2) interpolated, NaN if unknown
    ball_pitch: np.ndarray                    # (n, 2) cm
    ball_detected: np.ndarray                 # (n,) bool, True if a real detection (not interpolated)
    pos: dict                                 # tid -> (n, 2) smoothed pitch position cm (NaN if absent)
    speed: dict                               # tid -> (n,) km/h
    distance: dict                            # tid -> (n,) cumulative metres
    owner: np.ndarray                         # (n,) tid in possession or -1
    possession_team: np.ndarray               # (n,) TEAM_A / TEAM_B / -1
    team_colors_lab: np.ndarray = field(default=None)

    def possession_pct(self, t: int) -> tuple[float, float]:
        p = self.possession_team[: t + 1]
        a, b = (p == TEAM_A).sum(), (p == TEAM_B).sum()
        return (50.0, 50.0) if a + b == 0 else (100 * a / (a + b), 100 * b / (a + b))

    def team_distance_km(self, t: int, team: int) -> float:
        return sum(np.nan_to_num(d[t]) for tid, d in self.distance.items()
                   if self.track_role.get(tid) == team) / 1000.0


# --------------------------------------------------------------------------- homography
def compute_homographies(frames, conf_thr: float = C.KEYPOINT_CONF, win: int = C.HOMOGRAPHY_SMOOTH_FRAMES) -> list:
    """Frame->pitch homography per frame, with outlier rejection and temporal smoothing."""
    target = PITCH.vertices
    out = []
    for f in frames:
        m = f["kp_conf"] > conf_thr
        H = None
        if m.sum() >= C.MIN_KEYPOINTS:
            H, _ = cv2.findHomography(f["kp_xy"][m].astype(np.float32), target[m], cv2.RANSAC, C.RANSAC_REPROJ_CM)
        out.append(H)

    # Robust temporal filtering. Each homography is summarised by where a fixed grid of image
    # "probe" points lands on the pitch. Frames whose probes deviate from the temporal median
    # are bad keypoint predictions and are dropped; the rest are smoothed and re-fitted.
    probes = np.array(C.HOMOGRAPHY_PROBES_PX, np.float32)
    n = len(out)
    P = np.full((n, len(probes) * 2), np.nan, np.float32)
    for i, H in enumerate(out):
        if H is not None:
            P[i] = project(probes, H).reshape(-1)
    med = pd.DataFrame(P).rolling(C.HOMOGRAPHY_MEDIAN_FRAMES, center=True, min_periods=1).median().to_numpy()
    dev = np.nanmax(np.abs(P - med).reshape(n, -1, 2), axis=(1, 2)) if n else np.zeros(0)
    P[~(dev < C.HOMOGRAPHY_OUTLIER_CM)] = np.nan
    P = pd.DataFrame(P).interpolate(limit_direction="both").to_numpy()
    P = pd.DataFrame(P).rolling(win, center=True, min_periods=1).mean().to_numpy(np.float32)
    smoothed = []
    for i in range(n):
        if np.isnan(P[i]).any():
            smoothed.append(None)
            continue
        H, _ = cv2.findHomography(probes, P[i].reshape(-1, 2))
        smoothed.append(H)
    return smoothed


def project(points: np.ndarray, H) -> np.ndarray:
    if H is None or len(points) == 0:
        return np.full((len(points), 2), np.nan, np.float32)
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


# --------------------------------------------------------------------------- teams
def assign_teams(frames, homographies, seed: int = C.TEAM_SEED):
    """Cluster player jersey colours into two teams; vote per track; place goalkeepers by side."""
    cls_votes = defaultdict(Counter)
    for f in frames:
        for tid, c in zip(f["tid"], f["cls"]):
            cls_votes[int(tid)][int(c)] += 1
    track_class = {tid: v.most_common(1)[0][0] for tid, v in cls_votes.items()}

    feats = np.concatenate([f["feat"][f["cls"] == PLAYER] for f in frames])
    feats = feats[~np.isnan(feats).any(1)]
    rng = np.random.default_rng(seed)
    sample = feats[rng.choice(len(feats), min(len(feats), C.TEAM_SAMPLE_SIZE), replace=False)]
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(sample)
    # deterministic naming: the lighter kit (higher CIELAB L) is always TEAM_A
    order = np.argsort(-km.cluster_centers_[:, 0])
    remap = {int(order[0]): TEAM_A, int(order[1]): TEAM_B}
    centers = km.cluster_centers_[order]

    team_votes = defaultdict(Counter)
    for f in frames:
        m = (f["cls"] == PLAYER) & ~np.isnan(f["feat"]).any(1)
        if m.any():
            for tid, lab in zip(f["tid"][m], km.predict(f["feat"][m])):
                team_votes[int(tid)][remap[int(lab)]] += 1

    role = {}
    for tid, c in track_class.items():
        if c == REFEREE:
            role[tid] = REF
        elif tid in team_votes:
            role[tid] = team_votes[tid].most_common(1)[0][0]

    # goalkeepers wear different kits: assign them to the team whose players are on their side
    team_x = {TEAM_A: [], TEAM_B: []}
    gk_x = defaultdict(list)
    for f, H in zip(frames, homographies):
        feet = np.stack([(f["xyxy"][:, 0] + f["xyxy"][:, 2]) / 2, f["xyxy"][:, 3]], 1) if len(f["tid"]) else np.zeros((0, 2))
        xy = project(feet, H)
        for tid, p in zip(f["tid"], xy):
            tid = int(tid)
            if np.isnan(p).any():
                continue
            if track_class.get(tid) == GOALKEEPER:
                gk_x[tid].append(p[0])
            elif role.get(tid) in (TEAM_A, TEAM_B):
                team_x[role[tid]].append(p[0])
    ca, cb = np.mean(team_x[TEAM_A] or [0]), np.mean(team_x[TEAM_B] or [PITCH.length])
    for tid, xs in gk_x.items():
        x = np.mean(xs)
        role[tid] = TEAM_A if abs(x - ca) < abs(x - cb) else TEAM_B
    return role, track_class, centers


# --------------------------------------------------------------------------- ball
def ball_trajectory(frames, max_jump_px: float = C.BALL_MAX_JUMP_PX, max_gap: int = C.BALL_MAX_GAP_FRAMES):
    n = len(frames)
    raw = np.full((n, 2), np.nan, np.float32)
    for i, f in enumerate(frames):
        if f["ball"] is not None:
            b = f["ball"]
            raw[i] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    # outlier rejection: a detection far away from the last accepted one (relative to the gap) is noise
    clean = np.full_like(raw, np.nan)
    last_i, last_p = None, None
    for i in range(n):
        if np.isnan(raw[i]).any():
            continue
        if last_p is None or np.linalg.norm(raw[i] - last_p) <= max_jump_px * (i - last_i) + C.BALL_JUMP_SLACK_PX:
            clean[i], last_i, last_p = raw[i], i, raw[i]
        elif i - last_i > 2 * max_gap:   # long time lost: accept as the new anchor
            clean[i], last_i, last_p = raw[i], i, raw[i]
    detected = ~np.isnan(clean[:, 0])
    df = pd.DataFrame(clean).interpolate(limit=max_gap, limit_area="inside")
    return df.to_numpy(np.float32).copy(), detected


# --------------------------------------------------------------------------- main
def analyse(data: dict) -> MatchAnalysis:
    frames, fps = data["frames"], data["fps"]
    n = len(frames)
    Hs = compute_homographies(frames)
    role, track_class, centers = assign_teams(frames, Hs)

    # positions on the pitch (cm)
    raw_pos = defaultdict(lambda: np.full((n, 2), np.nan, np.float32))
    for i, (f, H) in enumerate(zip(frames, Hs)):
        if not len(f["tid"]):
            continue
        b = f["xyxy"]
        feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], 1)
        # boxes cut by the image border have a wrong foot point -> no position for that frame
        m = C.BORDER_MARGIN_PX
        inside = (b[:, 0] > m) & (b[:, 2] < data["width"] - m) & (b[:, 3] < data["height"] - m)
        for tid, p, ok in zip(f["tid"], project(feet, H), inside):
            if ok:
                raw_pos[int(tid)][i] = p

    pos, speed, dist = {}, {}, {}
    win = max(int(fps * C.SPEED_WINDOW_S), 2)
    for tid, p in raw_pos.items():
        s = pd.DataFrame(p).rolling(C.POSITION_MEDIAN_FRAMES, center=True, min_periods=1).median()
        s = s.rolling(C.POSITION_MEAN_FRAMES, center=True, min_periods=1).mean().to_numpy(np.float32).copy()
        s[np.isnan(p[:, 0])] = np.nan
        pos[tid] = s
        step = np.linalg.norm(np.diff(s, axis=0, prepend=s[:1]), axis=1) / 100.0          # metres per frame
        disp = np.full(n, np.nan, np.float32)
        disp[win:] = np.linalg.norm(s[win:] - s[:-win], axis=1) / 100.0
        kmh = disp / (win / fps) * 3.6
        kmh = pd.Series(kmh).rolling(C.SPEED_MEDIAN_FRAMES, center=True, min_periods=1).median().to_numpy(np.float32).copy()
        kmh[np.isnan(p[:, 0])] = np.nan
        # Physically impossible speeds come from homography error (e.g. players far from any
        # visible pitch landmark). Drop the whole stretch around them, not just the peak.
        impossible = np.nan_to_num(kmh) > C.MAX_SPEED_KMH
        impossible = np.convolve(impossible, np.ones(2 * win + 1), mode="same") > 0
        kmh[impossible] = np.nan
        step[impossible | np.isnan(step) | np.isnan(kmh)] = 0.0
        speed[tid], dist[tid] = kmh, np.cumsum(step)

    ball_px, ball_det = ball_trajectory(frames)
    ball_pitch = np.stack([project(ball_px[i:i + 1], Hs[i])[0] if not np.isnan(ball_px[i, 0])
                           else np.array([np.nan, np.nan], np.float32) for i in range(n)])

    owner, poss_team = possession(frames, ball_px, role)
    return MatchAnalysis(fps=fps, n=n, homographies=Hs, track_role=role, track_class=track_class,
                         ball_px=ball_px, ball_pitch=ball_pitch, ball_detected=ball_det, pos=pos,
                         speed=speed, distance=dist, owner=owner, possession_team=poss_team,
                         team_colors_lab=centers)


def possession(frames, ball_px, role, hold: int = C.POSSESSION_HOLD_FRAMES):
    """Closest outfield player / keeper to the ball (in image space, scaled by player height)."""
    n = len(frames)
    cand = np.full(n, -1)
    for i, f in enumerate(frames):
        b = ball_px[i]
        if np.isnan(b[0]) or not len(f["tid"]):
            continue
        best, best_d = -1, 1e9
        for tid, box in zip(f["tid"], f["xyxy"]):
            if role.get(int(tid)) not in (TEAM_A, TEAM_B):
                continue
            h = box[3] - box[1]
            foot = np.array([(box[0] + box[2]) / 2, box[3]])
            d = np.linalg.norm(foot - b)
            if d < max(C.POSSESSION_MIN_DIST_PX, C.POSSESSION_HEIGHT_FRACTION * h) and d < best_d:
                best, best_d = int(tid), d
        cand[i] = best
    # hysteresis: a new owner must hold the ball for `hold` frames
    owner = np.full(n, -1)
    cur, run, last = -1, 0, -1
    for i in range(n):
        c = cand[i]
        if c == last and c != -1:
            run += 1
        else:
            run, last = (1 if c != -1 else 0), c
        if c != -1 and run >= hold:
            cur = c
        owner[i] = cur
    team = np.array([role.get(int(o), -1) if o != -1 else -1 for o in owner])
    return owner, team
