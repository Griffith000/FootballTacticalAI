"""Football Tactical AI — command line entry point.

    python -m src.main --video data/videos/0bfacc_0.mp4
    python -m src.main --video data/videos/0bfacc_0.mp4 --max-frames 100     # quick preview
    python -m src.main --video ... --render-only                              # re-draw from cache
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2

from .analysis import TEAM_A, TEAM_B, analyse
from .infer import run_inference
from .render import Renderer

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description="Football Tactical AI")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None, help="output .mp4 (default outputs/<name>_tactical.mp4)")
    ap.add_argument("--player-model", default=str(ROOT / "models/football-player-detection.pt"))
    ap.add_argument("--pitch-model", default=str(ROOT / "models/football-pitch-detection.pt"))
    ap.add_argument("--ball-model", default=str(ROOT / "models/football-ball-detection.pt"),
                    help="fallback ball detector ('' to disable)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--render-only", action="store_true", help="skip inference, reuse cached detections")
    ap.add_argument("--preview", type=int, default=None, help="only write a PNG of this frame index")
    ap.add_argument("--team-a", default=None, help="display name of the lighter-kit team")
    ap.add_argument("--team-b", default=None, help="display name of the darker-kit team")
    ap.add_argument("--radar-pos", choices=("br", "bl"), default="br", help="radar corner: bottom-right / bottom-left")
    a = ap.parse_args()

    name = Path(a.video).stem + (f"_{a.start}_{a.max_frames}" if a.max_frames else "")
    cache = ROOT / "outputs/cache" / f"{name}.pkl"
    out = Path(a.out) if a.out else ROOT / "outputs" / f"{name}_tactical.mp4"

    if a.render_only or a.preview is not None:
        with open(cache, "rb") as f:
            data = pickle.load(f)
    else:
        data = run_inference(a.video, cache, a.player_model, a.pitch_model, a.ball_model or None,
                             start=a.start, max_frames=a.max_frames)
        print(f"inference: {len(data['frames'])} frames in {data['seconds'] / 60:.1f} min")

    an = analyse(data)
    r = Renderer(data, an, team_names={TEAM_A: a.team_a, TEAM_B: a.team_b}, radar_pos=a.radar_pos)
    if a.preview is not None:
        cap = cv2.VideoCapture(data["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, data["start"] + a.preview)
        ok, frame = cap.read()
        p = out.with_name(f"{name}_preview_{a.preview}.png")
        cv2.imwrite(str(p), r.compose(frame, a.preview))
        cv2.imwrite(str(out.with_name(f"{name}_summary.png")), r.summary())
        print("wrote", p)
        return
    r.render(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
