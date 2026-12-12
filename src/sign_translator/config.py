"""Paths and constants shared by the build script, training and the live app."""

from pathlib import Path

# ---- Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "asl-signs-hands"
LANDMARKS_PARQUET = RAW_DIR / "landmarks.parquet"
TRAIN_CSV = RAW_DIR / "train.csv"
LABEL_MAP_JSON = RAW_DIR / "sign_to_prediction_index_map.json"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# ---- Model input
FRAMES = 32              # every clip is resampled to this many frames
N_FEATURES = 84          # 2 hands x 21 points x (x, y); z is not used
DATASET_FPS = 20         # dataset recorded at ~20 fps; live app must match
LEFT_HANDED = False      # for the live app: True -> mirror the webcam clip

# ---- Landmarks
HAND_POINTS = 21
LEFT_SHOULDER = 11       # MediaPipe pose landmark indices
RIGHT_SHOULDER = 12
MIN_SHOULDER_WIDTH = 1e-3  # below this (image fractions) the clip can't be normalized

# ---- Dataset build
SEED = 42
TEST_SIGNERS = 4         # about 4 average-sized signers ...
TEST_SHARE = 0.20        # ... holding about 20% of the clips
N_SMALLEST_ALWAYS_TRAIN = 4
