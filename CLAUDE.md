# CLAUDE.md

## Context

- **Goal:** word-level ASL recognition from a webcam, shown as English subtitles.
- **Planned pipeline:** webcam (OpenCV) -> MediaPipe Holistic -> hand keypoints
  -> LSTM -> word predictions -> LLM (Gemini; local Ollama as backup) rewrites words into a sentence.
- **Dataset:** Google "Isolated Sign Language Recognition" (Kaggle competition
  `asl-signs`), already MediaPipe landmarks in parquet files. The full download
  is ~40 GB (mostly face). We use a hands + pose extract made on Kaggle with
  `scripts/extract_hands.py`, stored locally in `data/asl-signs-hands/`
  (`landmarks.parquet`, `train.csv`, `sign_to_prediction_index_map.json`).
  `scripts/download_data.py` (full 40 GB into `data/asl-signs/`) is the fallback.
- **Hardware:** laptop with 8 GB RAM. Keep things lightweight.
- **Design details** are decided by the user after exploring the data together
  (`notebooks/01_exploration.ipynb`) and recorded under "Decisions". Don't assume
  anything that isn't recorded there.

## Rules

1. Never commit `data/`, model files, or any credentials. **One exception:** the final
   model in `models/final/` (model file + label map) is committed, so the webcam app runs
   without the dataset. Checkpoints and experiments stay in `models/` (ignored).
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
├── data/                   # git-ignored
│   ├── asl-signs-hands/    #   raw: landmarks.parquet, train.csv, label map
│   └── processed/          #   built: X.npy, y.npy, meta.csv
├── models/                 # git-ignored (checkpoints, experiments) ...
│   └── final/              #   ... except this: the committed final model + label map
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb         # builds data/processed/
│   ├── 02_preprocessing_checks.ipynb  # part 1: checks preprocess_clip; part 2: checks the built files
│   └── 03_training.ipynb              # trains the LSTM, saves models/final/
├── scripts/
│   ├── live_app.py         # the webcam app (demo)
│   ├── extract_hands.py    # runs ON KAGGLE: hands + pose subset of asl-signs
│   └── download_data.py    # fallback: full 40 GB download + unzip
├── src/
│   └── sign_translator/
│       ├── __init__.py
│       ├── config.py       # paths and constants
│       ├── preprocessing.py  # preprocess_clip(): THE shared per-clip function
│       └── model.py          # SignLSTM + save_model/load_model (shared with the live app)
└── tests/
```

## Decisions

- **2026-12-11 — Data source:** don't download the full 40 GB locally (too slow).
  Run `scripts/extract_hands.py` in a Kaggle Notebook and download only its output.
- **2026-12-11 — Landmarks kept:** `left_hand`, `right_hand` and `pose`. The 468
  face landmarks are dropped. All frames and raw x/y/z (including NaNs) are kept
  as-is; this is a subset, not preprocessing.
- **2026-12-12 — Model input** (`src/sign_translator/config.py`): `FRAMES = 32`,
  `N_FEATURES = 84` (2 hands x 21 points x (x, y); z not used), `DATASET_FPS = 20`
  (dataset recorded at ~20 fps; the live app must match), `LEFT_HANDED = False`
  (live app setting).
- **2026-12-12 — Shared function:** `preprocess_clip(clip, mirror=...)` in
  `src/sign_translator/preprocessing.py` takes one clip's raw rows (hands + pose 11/12)
  and returns float32 `(FRAMES, 84)`. Used by both the build script and the live app;
  no dataset-wide stats, no signer IDs. Steps, in order:
  1. x and y only; z dropped.
  2. Real frame numbers, sorted; missing frame numbers (gaps) inserted and filled by
     linear interpolation.
  3. Per hand, undetected (NaN) frames filled by linear interpolation over time; at the
     start/end, copy the nearest detected frame; a hand never detected in the clip -> all zeros.
  4. `mirror=True`: x -> 1 - x for every point (shoulders too) and swap left/right hand
     slots, so the dominant hand is always in the right-hand slots.
  5. Normalize: subtract the shoulder midpoint (pose 11 + 12), divide by the shoulder
     width, using the clip's median shoulder positions (NaN ignored). Never-detected
     hands stay exactly 0. If the shoulders are unusable (never detected, or width
     < `MIN_SHOULDER_WIDTH`), the function raises `ValueError`.
  6. Resample to `FRAMES` frames: `np.linspace` from first to last frame, rounded.
  7. Output per frame: right hand 21 x (x, y), then left hand 21 x (x, y). No NaN.
  Pose points are only used for normalization, never output.
- **2026-12-12 — Dataset build** (`notebooks/02_preprocessing.ipynb` -> `data/processed/`;
  no separate build script or test files. Checks live in
  `notebooks/02_preprocessing_checks.ipynb`: part 1 checks `preprocess_clip` on made-up
  clips and must pass before building; part 2 checks the built files):
  - Left-handed signers: > 50% of their clips have more left-hand than right-hand
    frames -> all their clips get `mirror=True`.
  - Dropped: clips with no hand in any frame, and clips whose shoulders can't be used.
  - The parquet is not sorted by `sequence_id` numerically (it follows `train.csv`'s
    text order), but each clip's rows are in one block; it's streamed one row group at
    a time with the last clip carried over, and the notebook stops if a clip shows up twice.
  - Output: `X.npy` float32 (N, 32, 84) via a preallocated memmap, `y.npy` labels from
    the json map, `meta.csv` (sequence_id, participant_id, sign, label, mirrored, split).
- **2026-12-12 — Test split (by signer):** about 4 average-sized signers, together about
  20% of clips, chosen with seed 42. Never in test: signers missing some signs (30680,
  25571) and the 4 smallest signers (30680, 4718, 18796, 25571). Everyone else not
  picked is train. No validation split yet: validation will be `StratifiedGroupKFold`
  inside train.
- **2026-12-12 — Shipping the model:** the final model is committed in `models/final/`
  (the model file plus a copy of `sign_to_prediction_index_map.json`, which the app needs
  to turn predictions into words), so someone can run the webcam app after cloning,
  without the dataset or training. Keep one file with a fixed name and overwrite it when
  the final model changes (every committed version stays in git history). Checkpoints and
  experiments stay in `models/` and are ignored. Before publishing the repo, check the
  `asl-signs` competition rules allow sharing a model trained on its data.
- **2026-12-12 — Training** (`notebooks/03_training.ipynb`, model in `src/sign_translator/model.py`
  so the live app rebuilds the same model): PyTorch (CPU). `SignLSTM`: 2 LSTM layers x 128,
  dropout 0.3, batch 256. Input per frame = the 84 features + their frame-to-frame motion
  (computed inside the model, so `preprocess_clip` is unchanged); output averaged over all
  frames -> linear layer -> 250 classes. AdamW (lr 1e-3, weight decay 0.01) with cosine
  learning-rate decay over `MAX_EPOCHS`, label smoothing 0.1. Training-only augmentation in the
  notebook: random rotation (about +-11 degrees), scale (+-10%) and shift (+-0.1) per clip;
  never-detected (zero) points stay zero. (Added 2026-12-12 after the first run: ~43% val acc,
  last-frame output, plain Adam, no augmentation.)
  No hyperparameter tuning for the first run (tuning is optional, after the result; see the README).
  Validation: `StratifiedGroupKFold`, 3 folds inside train, grouped by signer; all 3 folds are
  trained, up to 60 epochs each (raised from 30 on 2026-12-12: folds 0 and 1 peaked at epoch 29 with val acc 0.428 and 0.443), early stopping after 5 epochs without a better validation
  accuracy. The final model is then retrained on 100% of train for the folds' average best
  epoch, evaluated once on the test signers, and saved with the label map to `models/final/`
  (`model.pt`, `sign_to_prediction_index_map.json`). Fold models aren't saved.
- **2026-12-13 — Live app** (`scripts/live_app.py`): MediaPipe Tasks `HolisticLandmarker`
  (mediapipe 1.4 dropped `mp.solutions`; the model file is downloaded to `models/mediapipe/`,
  ignored), fed at `DATASET_FPS`. A sign = frames from the first hand until no hand for 6 frames
  (max 80); classified with `preprocess_clip` + the final model. Demo vocabulary `DEMO_WORDS`
  (20 sentence-friendly words, chosen by per-sign test accuracy of the final model, dropping
  confused pairs; 93.6% correct within the 20 on test). `CONFIDENCE_THRESHOLD = 0.30` on the
  full-softmax probability (label smoothing aims at ~0.90; at 0.30 75% of test signs get a word,
  99% of them right). Sentences from Ollama (`OLLAMA_MODEL = "llama3.2:1b"`), plain words if
  it isn't running.
  Image shape (added 2026-12-13): the training videos are upright, height/width about 1.25
  (`DATASET_ASPECT`, measured from hand bone lengths), but webcams are wide. MediaPipe gives y as a
  fraction of the image height, so the app multiplies every y by (webcam height/width) / 1.25 before
  `preprocess_clip` (0.6 at 640x480). Without it, up-down signs failed live ("thank you" at 1-3%);
  simulating the stretch on test clips dropped median confidence from 0.74 to 0.28.
  Signing area (added 2026-12-13): a hand only counts while its wrist is at most `SIGNING_ZONE = 0.5`
  shoulder-widths below the shoulders (training clips start with the hand already in place: 95% at <= 0.43),
  so the hand rising into view and dropping away isn't recorded. Each live sign is saved to
  `data/live_signs/` (ignored) to check the app.
- **2026-12-13 — Sentences: Gemini, Ollama as backup** (user's choice): the local `llama3.2:1b` was
  wrong even at temperature 0 ("My dad is my dad.", dropped words). The app asks Gemini first
  (`GEMINI_MODEL = "gemini-3.5-flash-lite"`, thinking level "minimal", ~0.7 s; the
  `gemini-flash-latest` alias hung on 2026-12-13, REST, temperature 0, key `GEMINI_API_KEY` loaded from `.env`
  by the app and never printed), then Ollama, then shows the plain words. Only the recognized words are
  sent, never video or landmarks. The demo needs internet for Gemini.
