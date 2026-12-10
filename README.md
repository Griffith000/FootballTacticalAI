# ⚽ Football Tactical AI

**Turn raw broadcast football footage into a live tactical analysis — powered by Ultralytics YOLO.**

Player, referee & ball detection · multi-object tracking · automatic team identification ·
pitch keypoint detection · homography-based tactical radar · pitch control · possession, speed & distance stats

![demo](assets/demo.gif)

---

## ✨ What it does

| Feature | How it works |
|---|---|
| 🎯 **Detects** players, goalkeepers, referees and the ball | Ultralytics YOLO detector at 1280 px, with a dedicated ball detector as a fallback for small/blurred balls |
| 🔁 **Tracks** every player with a persistent ID | Ultralytics **ByteTrack** (tuned for 25 fps broadcast and occlusions) |
| 👕 **Identifies teams automatically** — no labels needed | Grass-masked CIELAB jersey colours → **KMeans (k=2)** → per-track majority vote. Goalkeepers are assigned by field side |
| 📐 **Understands the pitch** | Ultralytics YOLO **pose** model predicts 32 pitch landmarks every frame |
| 🗺️ **Tactical radar** (top-down 2D view) | RANSAC **homography** image → real pitch coordinates (metres), temporally smoothed, with jump rejection |
| 🟦🟪 **Pitch control** | Voronoi-style nearest-player ownership of every part of the pitch |
| ⚡ **Speed (km/h) and distance covered** | Computed in real-world metres on the radar plane, smoothed, physically-implausible values rejected |
| 🔵 **Ball possession %** | Closest player to the ball with hysteresis, accumulated per team |
| 🌀 **Ball trajectory** | Outlier rejection + interpolation of missed detections |
| 🔥 **End-of-clip summary** | Team heatmaps, possession, distance and top speed |

## 📊 Results on a 30 s Bundesliga clip (750 frames, 1080p)

| Metric | Result |
|---|---|
| Pitch keypoints usable for homography | **750 / 750 frames (100 %)** |
| Ball detected | **712 / 750 frames** by the models (+ interpolation for the rest) |
| Players tracked | 29 track IDs for ~25 people on screen — very few ID switches |
| Team assignment | Fully automatic and unsupervised (white vs red kits separated correctly) |
| Radar stability | median camera-view drift **4 cm / frame** after outlier rejection + smoothing |
| Speeds | median 7.7 km/h, 99th pct 24 km/h, top sprint **33.6 km/h** — physically realistic |
| Inference speed (laptop CPU) | **1.2 s / frame** with the fine-tuned YOLO11m models (3.3× faster than the YOLOv8x baseline) |

A second, more open clip (`2e57b9_0`) gives 69 % / 31 % possession, a median running speed of 10 km/h and a
top sprint of 33.6 km/h — its heatmaps are shown below.

> **Note on speed:** positions come from a single broadcast camera, so players far from any visible pitch
> landmark can be projected less accurately. Readings above 34 km/h (faster than elite sprinters) are treated
> as projection error and that stretch is excluded from speed and distance.

![](assets/frame.jpg)  
![](assets/summary.png)

## 🧠 Pipeline

```
                    ┌─► YOLO detect (players/GK/ref/ball) ─► ByteTrack ─► jersey colour ─► KMeans teams ─┐
 broadcast frame ───┤                                                                                    ├─► stats + rendering
                    └─► YOLO pose (32 pitch keypoints) ─► RANSAC homography (smoothed) ─► pitch coords 
```

The work is split into two passes so the expensive part only runs once:

1. `src/infer.py` – runs the models + tracker and caches all raw results (`outputs/cache/*.pkl`).
2. `src/analysis.py` – teams, homographies, ball trajectory, speed / distance / possession.
3. `src/render.py` – broadcast overlay, radar, HUD and summary card → H.264 MP4.

Re-styling the video takes seconds with `--render-only`, no re-inference needed.

## 🚀 Quick start

```bash
# full clip
python -m src.main --video data/videos/0bfacc_0.mp4

# second input: 15 s 720p clip
python -m src.main --video data/videos/15sec_input_720p.mp4

# quick test on the first 100 frames
python -m src.main --video data/videos/0bfacc_0.mp4 --max-frames 100

# re-draw from cached detections (fast)
python -m src.main --video data/videos/0bfacc_0.mp4 --render-only

# a single annotated frame as PNG
python -m src.main --video data/videos/0bfacc_0.mp4 --preview 300

# team names and radar corner (bottom-right "br" or bottom-left "bl")
python -m src.main --video data/videos/0bfacc_0.mp4 --render-only --team-a "VfB Stuttgart" --team-b "Opponent" --radar-pos bl
```

The overlay is laid out at 1920 px and scales to any video resolution. Team A is always the lighter kit.

Output: `outputs/<clip>_tactical.mp4` and `outputs/<clip>_tactical_summary.png`.

## 🏋️ Training the models

All three models were **fine-tuned from YOLO11 by me** on a Kaggle T4 GPU, fully from the command line
(`kaggle datasets create` → `kaggle kernels push` → `kaggle kernels output`).
The training notebook, logs and outputs are public on Kaggle:
[**football-tactical-ai-training**](https://www.kaggle.com/code/ghassenlatrach/football-tactical-ai-training).

| Weights | Task | Base | Img size | Epochs | GPU time | Validation result |
|---|---|---|---|---|---|---|
| `football-player-detection.pt` | detect: ball, goalkeeper, player, referee | `yolo11m.pt` | 1280 | 76 (early stop) | 38 min | **mAP50 0.870** · mAP50-95 0.663 |
| `football-ball-detection.pt` | detect: ball (small-object specialist) | `yolo11m.pt` | 1280 | 60 | 3.6 h | **mAP50 0.973** · mAP50-95 0.633 |
| `football-pitch-detection.pt` | pose: 32 pitch keypoints | `yolo11m-pose.pt` | 640 | 150 | 20 min | **keypoint mAP50 1.000** · mAP50-95 0.497 |

Per-class mAP50 of the player detector: player **0.988** · referee **0.990** · goalkeeper **0.912** · ball 0.589
(the ball is tiny at full-pitch scale, which is exactly why the pipeline adds the dedicated ball detector).

![](assets/training/players_results.png)![](assets/training/players_confusion_matrix_normalized.png)  
![](assets/training/pitch_val_batch0_pred.jpg)![](assets/training/players_val_batch0_pred.jpg)

**Reproduce:**

```bash
setx ROBOFLOW_API_KEY "<your key>"              # Windows (export on Linux/macOS)
python kaggle/prepare_datasets.py               # Roboflow -> private Kaggle dataset
kaggle kernels push -p kaggle/kernel --accelerator NvidiaTeslaT4
kaggle kernels status <user>/football-tactical-ai-training
kaggle kernels output <user>/football-tactical-ai-training -p kaggle/output
```

Or open [`notebooks/train_models_kaggle.ipynb`](notebooks/train_models_kaggle.ipynb) in Kaggle / Colab and run all cells.

## 📁 Project structure

```
FootballTacticalAI/
├── src/
│   ├── main.py        # CLI
│   ├── config.py      # every tuned threshold, with its unit and reason
│   ├── infer.py       # YOLO + ByteTrack inference pass (cached)
│   ├── analysis.py    # teams, homography, ball trajectory, stats
│   ├── render.py      # overlays, tactical radar, HUD, summary card, H.264 export
│   └── pitch.py       # FIFA pitch geometry + radar drawing
├── configs/bytetrack.yaml
├── notebooks/train_models_kaggle.ipynb
├── kaggle/            # CLI training: dataset upload + GPU kernel
├── models/            # trained weights (included)
├── data/videos/       # sample input clips
└── outputs/           # rendered videos (not committed)
```

## ⚙️ Performance

Runs on a plain laptop **CPU** (no GPU): ≈1.2 s per 1080p frame for detection + ball + pitch keypoints, so a
30 s clip takes ~15 min to analyse once; re-rendering from cache takes about a minute. With a CUDA GPU
it runs in near real time.

## 🔭 Ideas for future work

- Pass and shot detection from possession changes
- Team formation detection (4-4-2, 4-3-3 …) from radar positions
- Export to OpenVINO / TensorRT for real-time inference
- Re-identification to keep IDs when players leave and re-enter the frame

## 🙏 Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) – detection, pose and ByteTrack tracking
- Training data from Roboflow Universe, all CC BY 4.0 (downloaded by `kaggle/prepare_datasets.py`):
  - [football-players-detection v10](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/10) – 312 images, boxes for ball / goalkeeper / player / referee
  - [football-ball-detection v2](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg/dataset/2) – 2,226 images, ball boxes
  - [football-field-detection v12](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi/dataset/12) – 276 images, 32 pitch keypoints
- Pitch keypoint layout and early baseline from [Roboflow Sports](https://github.com/roboflow/sports) (MIT)
- Sample clips: [DFL – Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout) (Kaggle)
- [Supervision](https://github.com/roboflow/supervision), OpenCV, scikit-learn
- [Barlow](https://github.com/jpt/barlow) font (SIL Open Font License, `assets/fonts/OFL.txt`)

## 📄 License

AGPL-3.0, following Ultralytics' license.
