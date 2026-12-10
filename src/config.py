"""Every hand-tuned number in the pipeline, with its unit and why it has that value.

Values were chosen by experiment on 25 fps, 1080p Bundesliga broadcast clips.
Tracker settings live separately in configs/bytetrack.yaml (Ultralytics' format).
"""

# --------------------------------------------------------------------------- inference (src/infer.py)
PLAYER_IMGSZ = 1280           # px; players and the ball are small in a wide broadcast shot
PLAYER_CONF = 0.1             # keep weak detections so ByteTrack's 2nd stage can recover occluded players
BALL_CONF = 0.2               # min confidence for a ball box from the player model
BALL_MODEL_IMGSZ = 1280       # px; the fallback ball model needs full resolution for a ~10 px ball
BALL_MODEL_CONF = 0.25        # min confidence for the fallback ball model
PITCH_CONF = 0.3              # min confidence for the pitch keypoint model's detection

# jersey colour crop, as fractions of the player box: the torso, away from head, legs and arms
JERSEY_TOP, JERSEY_BOTTOM = 0.15, 0.50
JERSEY_SIDE = 0.20
# HSV range treated as grass and removed from the jersey crop (OpenCV hue is 0-179)
GRASS_HUE = (30, 90)
GRASS_MIN_SAT, GRASS_MIN_VAL = 50, 40
JERSEY_MIN_PIXELS = 8         # fewer non-grass pixels than this: use the whole crop instead

# --------------------------------------------------------------------------- homography (src/analysis.py)
KEYPOINT_CONF = 0.5           # only pitch landmarks the model is at least 50% sure of
MIN_KEYPOINTS = 4             # a homography needs at least 4 point pairs
RANSAC_REPROJ_CM = 150.0      # landmark more than 1.5 m off the fitted mapping is ignored as an outlier
# shortcut: probe points are fixed 1080p pixels, express them as fractions of the frame for other resolutions
HOMOGRAPHY_PROBES_PX = [(x, y) for x in (300, 760, 1160, 1620) for y in (420, 680, 940)]
HOMOGRAPHY_MEDIAN_FRAMES = 9  # window of the median the outlier test compares against
HOMOGRAPHY_OUTLIER_CM = 250   # a frame whose mapping jumps > 2.5 m from that median is a bad prediction
HOMOGRAPHY_SMOOTH_FRAMES = 7  # moving-average window over the remaining frames

# --------------------------------------------------------------------------- teams
TEAM_SAMPLE_SIZE = 4000       # jersey colours sampled for KMeans; enough for 2 clusters, keeps it fast
TEAM_SEED = 0                 # fixed so the team split is reproducible

# --------------------------------------------------------------------------- players
BORDER_MARGIN_PX = 4          # box this close to the frame edge is cut off, so its foot point is wrong
POSITION_MEDIAN_FRAMES = 9    # removes bounding-box jitter spikes (~0.36 s at 25 fps)
POSITION_MEAN_FRAMES = 9      # then smooths what is left
SPEED_WINDOW_S = 0.5          # speed = distance moved over this window; shorter is too noisy
SPEED_MEDIAN_FRAMES = 9       # final smoothing of the speed curve
MAX_SPEED_KMH = 34.0          # elite sprinters peak ~36 km/h; above this it is projection error

# --------------------------------------------------------------------------- ball
BALL_MAX_JUMP_PX = 90.0       # max plausible ball movement per frame in the image
BALL_JUMP_SLACK_PX = 40.0     # extra tolerance on top, for detection jitter
BALL_MAX_GAP_FRAMES = 20      # interpolate missed detections over at most 0.8 s

# --------------------------------------------------------------------------- possession
POSSESSION_MIN_DIST_PX = 35.0     # ball within this distance of a player's feet...
POSSESSION_HEIGHT_FRACTION = 0.7  # ...or within 0.7 x their box height (closer players look bigger)
POSSESSION_HOLD_FRAMES = 3        # a new owner must be closest this many frames, so possession does not flicker

# --------------------------------------------------------------------------- display (src/render.py)
SPEED_LABEL_KMH = 15.0        # only label running players (and the ball carrier) with their speed
MIN_POSSESSION_S = 2.0        # seconds of owned ball before possession % is shown
SHORT_CLIP_S = 10.0           # summary warns that stats are indicative below this
PITCH_CONTROL_OPACITY = 0.22  # radar shading strength; higher hides the player dots
