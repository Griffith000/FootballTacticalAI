"""Pass 2b — draw the broadcast overlay, tactical radar, live stats and the end-of-clip summary."""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .analysis import REF, TEAM_A, TEAM_B, MatchAnalysis, project
from .config import MIN_POSSESSION_S, PITCH_CONTROL_OPACITY, SHORT_CLIP_S, SPEED_LABEL_KMH
from .pitch import PITCH, Radar

# colours (RGB)
COL = {TEAM_A: (0, 191, 255), TEAM_B: (255, 20, 147), REF: (255, 215, 0)}
WHITE, DARK, MUTED = (255, 255, 255), (14, 17, 22), (160, 168, 180)
BGR = {k: v[::-1] for k, v in COL.items()}
DEFAULT_TEAM_NAME = {TEAM_A: "TEAM A", TEAM_B: "TEAM B"}

BASE_WIDTH = 1920             # layout is designed at 1080p and scaled to the video width

FONT_DIR = Path(__file__).resolve().parents[1] / "assets/fonts"
FONT_FILES = {
    "bold": [FONT_DIR / "Barlow-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    "regular": [FONT_DIR / "Barlow-Regular.ttf", "DejaVuSans.ttf", "Arial.ttf"],
    "semibold": [FONT_DIR / "Barlow-SemiBold.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"],
}


@lru_cache(maxsize=64)
def font(kind: str, size: int):
    for f in FONT_FILES[kind]:
        try:
            return ImageFont.truetype(str(f), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


class TextLayer:
    """Collects text draws and renders them in one PIL pass (much nicer than cv2 fonts)."""

    def __init__(self, scale: float = 1.0):
        self.items = []
        self.scale = scale

    def add(self, xy, text, size, color=WHITE, kind="bold", anchor="la", shadow=False):
        size = max(8, round(size * self.scale))
        self.items.append((tuple(map(int, xy)), str(text), size, color, kind, anchor, shadow))

    def draw(self, img: np.ndarray) -> np.ndarray:
        if not self.items:
            return img
        pil = Image.fromarray(img[..., ::-1])
        d = ImageDraw.Draw(pil)
        for xy, text, size, color, kind, anchor, shadow in self.items:
            f = font(kind, size)
            if shadow:
                d.text((xy[0] + 1, xy[1] + 2), text, font=f, fill=(0, 0, 0), anchor=anchor)
            d.text(xy, text, font=f, fill=color, anchor=anchor)
        return np.ascontiguousarray(np.asarray(pil)[..., ::-1])


def panel(img, x, y, w, h, alpha=0.72, color=DARK, r=14):
    """Translucent rounded rectangle."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    roi = img[y:y + h, x:x + w]
    over = roi.copy()
    c = color[::-1]
    cv2.rectangle(over, (r, 0), (w - r, h), c, -1)
    cv2.rectangle(over, (0, r), (w, h - r), c, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(over, (cx, cy), r, c, -1, cv2.LINE_AA)
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    a = (mask[..., None] / 255.0) * alpha
    img[y:y + h, x:x + w] = (roi * (1 - a) + over * a).astype(np.uint8)


def lab_to_rgb(lab):
    px = np.uint8([[np.clip(lab, 0, 255)]])
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0])

class Renderer:
    def __init__(self, data: dict, an: MatchAnalysis, team_names: dict | None = None, radar_pos: str = "br"):
        self.data, self.an = data, an
        self.s = data["width"] / BASE_WIDTH
        self.team_name = {**DEFAULT_TEAM_NAME, **{k: v.upper() for k, v in (team_names or {}).items() if v}}
        self.radar_pos = radar_pos
        self.radar = Radar(scale=0.04 * self.s, padding=self.u(22))
        rw, rh = self.radar.w, self.radar.h
        # pitch-control (Voronoi) grid in pitch coordinates, sampled every 3 radar pixels
        gx, gy = np.meshgrid(np.arange(0, rw, 3), np.arange(0, rh, 3))
        self.grid_px = (gx, gy)
        self.grid_cm = ((np.stack([gx, gy], -1) - self.radar.padding) / self.radar.scale).reshape(-1, 2)
        self.kit = {t: lab_to_rgb(an.team_colors_lab[t]) for t in (TEAM_A, TEAM_B)} if an.team_colors_lab is not None else {}
        self.kit_bgr = {t: c[::-1] for t, c in self.kit.items()}
        self.top_speed = []  # running max (kmh, tid) per frame
        best = (0.0, -1)
        for i in range(an.n):
            for tid, s in an.speed.items():
                if an.track_role.get(tid) in (TEAM_A, TEAM_B) and not np.isnan(s[i]) and s[i] > best[0]:
                    best = (float(s[i]), tid)
            self.top_speed.append(best)

    def u(self, v: float) -> int:
        """Layout units: pixels at 1920 px width, scaled to the video."""
        return int(round(v * self.s))

    def text_layer(self) -> TextLayer:
        return TextLayer(self.s)

    def possession(self, i: int) -> tuple[float, float] | None:
        """Possession % up to frame i, or None while there is too little owned ball to be meaningful."""
        owned = (self.an.possession_team[: i + 1] >= 0).sum()
        return self.an.possession_pct(i) if owned >= MIN_POSSESSION_S * self.an.fps else None

    # ------------------------------------------------------------------ frame overlay
    def draw_players(self, img, txt, f, i):
        an, u = self.an, self.u
        for tid, box in zip(f["tid"], f["xyxy"]):
            tid = int(tid)
            role = an.track_role.get(tid)
            if role is None:
                continue
            x1, y1, x2, y2 = box
            cx, w = (x1 + x2) / 2, x2 - x1
            col = BGR[role]
            cv2.ellipse(img, (int(cx), int(y2)), (int(0.65 * w), int(0.22 * w)), 0, -45, 235, col, max(2, u(3)), cv2.LINE_AA)
            if role == REF:
                continue
            # id tag, outlined in the kit colour found by the clustering
            tw, th = u(34 if tid < 100 else 44), u(20)
            tx, ty = int(cx - tw / 2), int(y2 + 0.22 * w + u(6))
            cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), col, -1)
            if role in self.kit_bgr:
                cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), self.kit_bgr[role], max(1, u(2)))
            txt.add((cx, ty + th / 2), tid, 16, DARK, "bold", "mm")
            carrier = an.owner[i] == tid
            s = an.speed[tid][i] if tid in an.speed else np.nan
            if not np.isnan(s) and (s >= SPEED_LABEL_KMH or (carrier and s >= 1)):
                txt.add((cx, ty + th + u(12)), f"{s:.0f} km/h", 17, WHITE, "semibold", "mm", shadow=True)
            if carrier:
                h, hw, gap = u(18), u(11), u(10)
                pts = np.array([[cx - hw, y1 - h - gap], [cx + hw, y1 - h - gap], [cx, y1 - gap]], np.int32)
                cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
                cv2.polylines(img, [pts], True, (20, 20, 20), 2, cv2.LINE_AA)

    def draw_ball(self, img, i):
        an, u = self.an, self.u
        trail = [an.ball_px[j] for j in range(max(0, i - 18), i + 1) if not np.isnan(an.ball_px[j, 0])]
        for k in range(1, len(trail)):
            t = k / len(trail)
            cv2.line(img, tuple(map(int, trail[k - 1])), tuple(map(int, trail[k])),
                     (int(255 * t), int(255 * t), 255), max(1, int(u(4) * t)), cv2.LINE_AA)
        b = an.ball_px[i]
        if np.isnan(b[0]):
            return
        x, y = int(b[0]), int(b[1])
        pts = np.array([[x - u(10), y - u(30)], [x + u(10), y - u(30)], [x, y - u(14)]], np.int32)
        cv2.fillPoly(img, [pts], (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (0, 0, 0), 2, cv2.LINE_AA)

    # ------------------------------------------------------------------ radar
    def radar_image(self, f, i, txt_offset, txt) -> np.ndarray:
        an, R, u = self.an, self.radar, self.u
        img = R.base().copy()
        pts, roles, tids = [], [], []
        for tid in f["tid"]:
            tid = int(tid)
            if tid in an.pos and an.track_role.get(tid) is not None and not np.isnan(an.pos[tid][i, 0]):
                p = an.pos[tid][i]
                if -500 < p[0] < PITCH.length + 500 and -500 < p[1] < PITCH.width + 500:
                    pts.append(p), roles.append(an.track_role[tid]), tids.append(tid)
        pts, roles = np.array(pts, np.float32).reshape(-1, 2), np.array(roles)

        # pitch control: each grid cell belongs to the team of the nearest player
        team_m = (roles == TEAM_A) | (roles == TEAM_B)
        if team_m.sum() >= 2 and len(set(roles[team_m])) == 2:
            d = np.linalg.norm(self.grid_cm[:, None, :] - pts[team_m][None], axis=2)
            owner = roles[team_m][d.argmin(1)].reshape(self.grid_px[0].shape)
            tint = np.zeros((*owner.shape, 3), np.uint8)
            tint[owner == TEAM_A], tint[owner == TEAM_B] = BGR[TEAM_A], BGR[TEAM_B]
            tint = cv2.resize(tint, (R.w, R.h), interpolation=cv2.INTER_NEAREST)
            tint = cv2.GaussianBlur(tint, (9, 9), 0)
            field = np.zeros(img.shape[:2], bool)
            field[R.padding:R.h - R.padding, R.padding:R.w - R.padding] = True
            a = PITCH_CONTROL_OPACITY
            img[field] = (img[field] * (1 - a) + tint[field] * a).astype(np.uint8)
            lines = (R.base() > 200).all(2)
            img[lines] = R.base()[lines]

        # camera field of view
        H = an.homographies[i]
        if H is not None:
            W, Hh = self.data["width"], self.data["height"]
            corners = np.array([[0, Hh * 0.25], [W, Hh * 0.25], [W, Hh], [0, Hh]], np.float32)
            c = R.to_px(project(corners, H))
            if np.isfinite(c).all() and np.abs(c).max() < 5000:
                over = img.copy()
                cv2.fillPoly(over, [c.astype(np.int32)], (255, 255, 255))
                img = cv2.addWeighted(over, 0.10, img, 0.90, 0)
                cv2.polylines(img, [c.astype(np.int32)], True, (230, 230, 230), 1, cv2.LINE_AA)

        # ball trail + players + ball
        bt = [R.to_px(an.ball_pitch[j]) for j in range(max(0, i - 25), i + 1) if not np.isnan(an.ball_pitch[j, 0])]
        for k in range(1, len(bt)):
            cv2.line(img, tuple(map(int, bt[k - 1])), tuple(map(int, bt[k])), (255, 255, 255), 1, cv2.LINE_AA)
        for p, role, tid in zip(R.to_px(pts), roles, tids):
            x, y = int(p[0]), int(p[1])
            r = u(9) if role != REF else u(6)
            cv2.circle(img, (x, y), r + 2, (255, 255, 255) if an.owner[i] == tid else (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), r, BGR[role], -1, cv2.LINE_AA)
            if role != REF:
                txt.add((txt_offset[0] + x, txt_offset[1] + y), tid, 10, DARK, "bold", "mm")
        bp = an.ball_pitch[i]
        if not np.isnan(bp[0]):
            x, y = map(int, R.to_px(bp))
            cv2.circle(img, (x, y), u(6), (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), u(4), (255, 255, 255), -1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------ hud
    def draw_hud(self, img, txt, i):
        an, u = self.an, self.u
        x, y, w, h = u(32), u(32), u(430), u(262)
        pad = u(24)
        panel(img, x, y, w, h, alpha=0.86, r=u(14))
        poss = self.possession(i)
        txt.add((x + pad, y + u(22)), "BALL POSSESSION", 16, MUTED, "semibold")
        if poss is None:
            txt.add((x + w // 2, y + u(70)), "—", 44, MUTED, "bold", "mm")
        else:
            txt.add((x + pad, y + u(46)), f"{poss[0]:.0f}%", 44, COL[TEAM_A], "bold")
            txt.add((x + w - pad, y + u(46)), f"{poss[1]:.0f}%", 44, COL[TEAM_B], "bold", "ra")
        sw = u(22)
        for t, ax, anchor in ((TEAM_A, x + pad, "la"), (TEAM_B, x + w - pad, "ra")):
            has_kit = t in self.kit_bgr
            off = (sw + u(8)) if has_kit else 0
            txt.add((ax + (off if t == TEAM_A else -off), y + u(118)), self.team_name[t], 16, WHITE, "semibold",
                    "lm" if anchor == "la" else "rm")
            if has_kit:  # actual kit colour discovered by the clustering
                sx = ax if t == TEAM_A else ax - sw
                sy = y + u(118) - sw // 2
                cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), self.kit_bgr[t], -1)
                cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), (230, 230, 230), 1)
        bx, by, bw, bh = x + pad, y + u(138), w - 2 * pad, u(10)
        if poss is None:
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), MUTED[::-1], -1)
        else:
            split = int(bw * poss[0] / 100)
            cv2.rectangle(img, (bx, by), (bx + split, by + bh), BGR[TEAM_A], -1)
            cv2.rectangle(img, (bx + split, by), (bx + bw, by + bh), BGR[TEAM_B], -1)

        txt.add((x + pad, y + u(168)), "DISTANCE COVERED", 16, MUTED, "semibold")
        txt.add((x + pad, y + u(190)), f"{an.team_distance_km(i, TEAM_A):.2f} km", 26, COL[TEAM_A], "bold")
        txt.add((x + w - pad, y + u(190)), f"{an.team_distance_km(i, TEAM_B):.2f} km", 26, COL[TEAM_B], "bold", "ra")
        s, tid = self.top_speed[i]
        txt.add((x + pad, y + u(232)), "TOP SPEED", 16, MUTED, "semibold", "lm")
        if tid != -1:
            txt.add((x + w - pad, y + u(232)), f"#{tid}  {s:.1f} km/h", 22, COL[an.track_role[tid]], "bold", "rm")

        # branding (also covers the blanked black score-bug box present in the source clips)
        W = self.data["width"]
        bx0, right = u(1188), W - u(32)
        panel(img, bx0, u(52), right - bx0, u(112), alpha=0.97, r=u(14))
        txt.add((right - u(28), u(70)), "FOOTBALL TACTICAL AI", 38, WHITE, "bold", "ra")
        txt.add((right - u(28), u(122)), "Ultralytics YOLO  ·  ByteTrack  ·  Homography  ·  KMeans", 17, MUTED,
                "semibold", "ra")

    def radar_origin(self) -> tuple[int, int]:
        R, u = self.radar, self.u
        x = u(44) if self.radar_pos == "bl" else self.data["width"] - R.w - u(44)
        return x, self.data["height"] - R.h - u(40)

    def compose(self, frame, i) -> np.ndarray:
        f = self.data["frames"][i]
        img = frame.copy()
        u, R = self.u, self.radar
        txt = self.text_layer()
        self.draw_players(img, txt, f, i)
        self.draw_ball(img, i)
        img = txt.draw(img)          # player labels go *under* the HUD and radar
        txt = self.text_layer()
        self.draw_hud(img, txt, i)
        ox, oy = self.radar_origin()
        panel(img, ox - u(12), oy - u(44), R.w + u(24), R.h + u(56), alpha=0.75, r=u(14))
        txt.add((ox + u(4), oy - u(32)), "TACTICAL RADAR", 16, MUTED, "semibold")
        txt.add((ox + R.w - u(4), oy - u(32)), "shaded = pitch control", 14, MUTED, "regular", "ra")
        rad = self.radar_image(f, i, (ox, oy), txt)
        img[oy:oy + R.h, ox:ox + R.w] = cv2.addWeighted(rad, 0.85, img[oy:oy + R.h, ox:ox + R.w], 0.15, 0)
        return txt.draw(img)

    # ------------------------------------------------------------------ summary
    def heatmap(self, team, R: Radar | None = None) -> np.ndarray:
        R, an = R or self.radar, self.an
        acc = np.zeros((R.h, R.w), np.float32)
        for tid, p in an.pos.items():
            if an.track_role.get(tid) != team:
                continue
            q = R.to_px(p[~np.isnan(p[:, 0])]).astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 0] < R.w) & (q[:, 1] >= 0) & (q[:, 1] < R.h)]
            np.add.at(acc, (q[:, 1], q[:, 0]), 1)
        acc = cv2.GaussianBlur(acc, (0, 0), 14 * self.s)
        acc = (acc / (acc.max() + 1e-6) * 255).astype(np.uint8)
        hm = cv2.applyColorMap(acc, cv2.COLORMAP_TURBO)
        a = (acc[..., None] / 255.0) ** 0.6 * 0.85
        img = (R.base() * (1 - a) + hm * a).astype(np.uint8)
        lines = (R.base() > 200).all(2)
        img[lines] = R.base()[lines]
        return img

    def summary(self) -> np.ndarray:
        an, u = self.an, self.u
        R = Radar(scale=0.064 * self.s, padding=u(22))
        W, Hh = self.data["width"], self.data["height"]
        img = np.full((Hh, W, 3), (22, 17, 14), np.uint8)
        txt = self.text_layer()
        seconds = an.n / an.fps
        players = sum(1 for r in an.track_role.values() if r != REF)
        txt.add((W // 2, u(70)), "MATCH ANALYSIS SUMMARY", 54, WHITE, "bold", "mm")
        txt.add((W // 2, u(118)), f"{seconds:.0f} seconds of play  ·  {players} players tracked", 22, MUTED,
                "semibold", "mm")
        if seconds < SHORT_CLIP_S:
            txt.add((W // 2, u(150)), f"Short clip — stats are indicative (under {SHORT_CLIP_S:.0f} s of play)",
                    18, COL[REF], "semibold", "mm")
        last = an.n - 1
        poss = self.possession(last)
        for k, t in enumerate((TEAM_A, TEAM_B)):
            cx = W // 4 + k * W // 2
            hm = self.heatmap(t, R)
            x0, y0 = cx - R.w // 2, u(250)
            panel(img, x0 - u(14), y0 - u(70), R.w + u(28), R.h + u(270), alpha=0.9, color=(28, 33, 40), r=u(14))
            txt.add((cx, y0 - u(38)), f"{self.team_name[t]}  —  HEATMAP", 26, COL[t], "bold", "mm")
            img[y0:y0 + R.h, x0:x0 + R.w] = hm
            ts = max(((float(np.nanmax(s)) if np.isfinite(s).any() else 0.0, tid) for tid, s in an.speed.items()
                      if an.track_role.get(tid) == t), default=(0.0, -1))
            stats = [("POSSESSION", "—" if poss is None else f"{poss[k]:.0f}%"),
                     ("DISTANCE", f"{an.team_distance_km(last, t):.2f} km"),
                     ("TOP SPEED", "—" if ts[1] == -1 or ts[0] == 0 else f"{ts[0]:.1f} km/h  (#{ts[1]})")]
            for j, (lab, val) in enumerate(stats):
                yy = y0 + R.h + u(46) + j * u(58)
                txt.add((x0 + u(10), yy), lab, 20, MUTED, "semibold", "lm")
                txt.add((x0 + R.w - u(10), yy), val, 34, WHITE, "bold", "rm")
        txt.add((W // 2, Hh - u(40)), "Built with Ultralytics YOLO  ·  ByteTrack  ·  OpenCV  ·  scikit-learn",
                20, MUTED, "semibold", "mm")
        return txt.draw(img)

    # ------------------------------------------------------------------ video
    def render(self, out_path: str | Path, summary_seconds: float = 5.0):
        W, Hh, fps = self.data["width"], self.data["height"], self.data["fps"]
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{Hh}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
            stdin=subprocess.PIPE)
        start, n = self.data["start"], self.an.n
        gen = sv.get_video_frames_generator(self.data["video"], start=start, end=start + n)
        for i, frame in enumerate(tqdm(gen, total=n, desc="render")):
            proc.stdin.write(self.compose(frame, i).tobytes())
        summ = self.summary()
        cv2.imwrite(str(Path(out_path).with_name(Path(out_path).stem + "_summary.png")), summ)
        for _ in range(int(summary_seconds * fps)):
            proc.stdin.write(summ.tobytes())
        proc.stdin.close()
        proc.wait()
        return out_path
