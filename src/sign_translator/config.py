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

# ---- Live app (scripts/live_app.py)
FINAL_MODEL = MODELS_DIR / "final" / "model.pt"
FINAL_LABEL_MAP = MODELS_DIR / "final" / "sign_to_prediction_index_map.json"
HOLISTIC_MODEL = MODELS_DIR / "mediapipe" / "holistic_landmarker.task"   # downloaded by the app; git-ignored
# Shape (height / width) of the training videos, measured from hand bone lengths in the data
# (upright phone videos). MediaPipe gives x and y as fractions of the image width and height,
# so on a wide webcam every up-down distance looks ~1.7x too big; the app rescales y to this shape.
DATASET_ASPECT = 1.25
# Demo vocabulary: the app only chooses between these words (empty list = all 250 signs).
# Picked from words you can build sentences with, by the final model's per-sign test accuracy,
# dropping pairs it confuses (please<->minemy, happy<->thankyou). 93.6% correct among these
# 20 words on the test signers (1,519 clips).
DEMO_WORDS = [
    "hello", "bye", "thankyou", "no", "who",
    "minemy", "mom", "dad",
    "hungry", "thirsty", "sad",
    "drink", "see",
    "water", "food", "icecream", "home", "TV",
    "now", "tomorrow",
]
# A word is shown only if its probability is at least this. Label smoothing 0.1 trained the model
# to aim for ~0.90 on the right sign (not 1.0), so a threshold near 0.9 would hide most correct
# answers. On the test signers (demo words): correct answers have median probability 0.78, wrong
# ones 0.03; at 0.30, 75% of signs get a word and 99% of those words are right.
CONFIDENCE_THRESHOLD = 0.30
OLLAMA_MODEL = "llama3.2:1b"     # small local LLM that turns the words into a sentence (optional)
# Sentences: Gemini (cloud, needs internet + GEMINI_API_KEY in .env) first, then Ollama, then plain words.
GEMINI_MODEL = "gemini-3.5-flash-lite"   # answered in 0.7 s; "gemini-flash-latest" hung (tested 2026-12-13)

# ---- Dataset build
SEED = 42
TEST_SIGNERS = 4         # about 4 average-sized signers ...
TEST_SHARE = 0.20        # ... holding about 20% of the clips
N_SMALLEST_ALWAYS_TRAIN = 4
