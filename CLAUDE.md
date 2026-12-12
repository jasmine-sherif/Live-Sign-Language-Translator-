# CLAUDE.md

## Context

- **Goal:** word-level ASL recognition from a webcam, shown as English subtitles.
- **Planned pipeline:** webcam (OpenCV) -> MediaPipe Holistic -> hand keypoints
  -> LSTM -> word predictions -> local LLM (Ollama) rewrites words into a sentence.
- **Dataset:** Google "Isolated Sign Language Recognition" (Kaggle competition
  `asl-signs`), already MediaPipe landmarks in parquet files. The full download
  is ~40 GB (mostly face). We use a hands + pose extract made on Kaggle with
  `scripts/extract_hands.py`, stored locally in `data/asl-signs-hands/`
  (`landmarks.parquet`, `train.csv`, `sign_to_prediction_index_map.json`).
  `scripts/download_data.py` (full 40 GB into `data/asl-signs/`) is the fallback.
- **Hardware:** laptop with 8 GB RAM. Keep things lightweight.
- **Design details** (frame count, features, normalization, thresholds) are NOT
  decided yet. They will be decided after exploring the data together. Don't
  assume them; record them under "Decisions" once agreed.

## Rules

1. Never commit `data/`, model files, or any credentials.
2. Never make git commits. The user commits.
3. Any train/val/test split must be by signer (`participant_id`), never random.
4. Preprocessing must live in ONE shared function, used by both training and
   the live app. Never duplicate it.
5. Never open, read, print, copy, or edit `.env` or any Kaggle token. Only
   `.env.example` may be read or edited.

## Folder layout

```
.
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .env.example            # template; real token goes in .env (git-ignored)
├── .gitignore
├── data/                   # git-ignored; dataset lives in data/asl-signs-hands/
├── models/                 # git-ignored; trained model files
├── notebooks/              # data exploration
├── scripts/
│   ├── extract_hands.py    # runs ON KAGGLE: hands + pose subset of asl-signs
│   └── download_data.py    # fallback: full 40 GB download + unzip
├── src/
│   └── sign_translator/
│       ├── __init__.py
│       └── config.py       # paths and constants (to be filled in)
└── tests/
```

## Decisions

- **2026-12-11 — Data source:** don't download the full 40 GB locally (too slow).
  Run `scripts/extract_hands.py` in a Kaggle Notebook and download only its output.
- **2026-12-11 — Landmarks kept:** `left_hand`, `right_hand` and `pose`. The 468
  face landmarks are dropped. All frames and raw x/y/z (including NaNs) are kept
  as-is; this is a subset, not preprocessing.
