# Live ASL Sign-Language Translator

A computer-vision project that recognises American Sign Language
signs at the word level from a live webcam feed and shows them as English
subtitles. Frames from the webcam (OpenCV) go through MediaPipe Holistic to
extract hand keypoints, an LSTM classifies sequences of keypoints into words,
and a local LLM (via Ollama) rewrites the predicted words into a natural
sentence. The model is trained on Google's
[Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs)
dataset, which ships as pre-extracted MediaPipe landmarks.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Getting the data

The full competition download is a ~40 GB zip, mostly face landmarks this
project doesn't use. The recommended route extracts only the hand and pose
landmarks on Kaggle's servers, so you download a much smaller file.

### Recommended: hands + pose extract via a Kaggle Notebook

This is the route this project uses. Everything happens in the browser while
logged in to Kaggle, so **no API token or `.env` is needed**.

1. Accept the competition rules at
   https://www.kaggle.com/competitions/asl-signs/data
2. On that page, click **Code -> New Notebook**. The competition data is
   attached automatically (check the **Input** panel on the right shows
   `asl-signs`).
3. Upload `scripts/extract_hands.py` to the notebook (**File -> Upload**, or
   **Add Input -> Upload**), or turn on Internet in the notebook settings and
   `git clone` this repo.
4. In a notebook cell, test on a few sequences first, then run the full extract:
   ```
   !python extract_hands.py --limit 200
   !python extract_hands.py
   ```
   Adjust the path to `extract_hands.py` to wherever it ended up (for example
   `/kaggle/input/<upload-name>/extract_hands.py`).
5. When it finishes, open the **Output** panel (`/kaggle/working/asl-signs-hands/`)
   and download `landmarks.parquet`, `train.csv` and
   `sign_to_prediction_index_map.json`.
6. Put the three files in `data/asl-signs-hands/` in this repo.

### Alternative: full 40 GB download

Only if you need the face landmarks too. Needs ~90 GB free disk space while
unzipping, can take many hours, and **requires a Kaggle API token** (the
Kaggle CLI runs on your own machine).

1. Accept the competition rules (step 1 above).
2. Generate an API token at https://www.kaggle.com/settings/api
3. Copy `.env.example` to `.env` and paste the token in:
   ```
   KAGGLE_API_TOKEN=<your token>
   ```
   `.env` is git-ignored. Never commit it.
4. Run:
   ```bash
   python scripts/download_data.py
   ```
   The data ends up in `data/asl-signs/`.

## How the project fits together

Training and the live app share **one** preprocessing function, `preprocess_clip`
(in `src/sign_translator/preprocessing.py`). That's what makes the model see the same
kind of input from the webcam as it saw during training.

```
 TRAINING (done once)                                 LIVE APP (scripts/live_app.py)
 ───────────────────                                  ──────────────────
 data/asl-signs-hands/landmarks.parquet               webcam (OpenCV)
        │  one clip's rows                                   │  ~20 frames per second
        │                                                    ▼
        │                                             MediaPipe Holistic
        │                                                    │  one clip's rows
        ▼                                                    ▼
   preprocess_clip(clip, mirror=...)  ◄── same function ──►  preprocess_clip(clip, mirror=LEFT_HANDED)
        │  (32, 84) per clip                                 │  (32, 84)
        ▼                                                    ▼
 data/processed/X.npy, y.npy, meta.csv                trained LSTM  ->  word, e.g. "drink"
        │                                                    │  a few words: "you" "drink" "water"
        ▼                                                    ▼
 train the LSTM  ->  models/                          local LLM (Ollama)  ->  "Do you want to drink water?"
```

### What each part is

| Part | What it does | Example |
|---|---|---|
| `notebooks/01_exploration.ipynb` | Looks at the data; decides nothing | "median clip length is 21 frames" |
| `src/sign_translator/config.py` | All settings in one place | `FRAMES = 32`, `LEFT_HANDED = False` |
| `src/sign_translator/preprocessing.py` | `preprocess_clip`: one clip in, one `(32, 84)` array out | see below |
| `notebooks/02_preprocessing.ipynb` | Runs `preprocess_clip` on every clip, builds `data/processed/` | `X.npy` shape `(94477, 32, 84)` |
| `notebooks/02_preprocessing_checks.ipynb` | Checks `preprocess_clip` before the build, and the built files after | "b) 3-frame dropout interpolated: OK" |
| `notebooks/03_training.ipynb` + `src/sign_translator/model.py` | Trains the LSTM on `data/processed/` (3 signer folds, then a final model on all of train, tested once) | the final model goes to `models/final/model.pt` (committed) |
| `scripts/live_app.py` | Webcam → MediaPipe → `preprocess_clip` → model → words → sentence (Gemini, Ollama as backup) | shows "drink" on screen |

### Example: what `preprocess_clip` does with one clip

The input is one clip in the same format as the parquet file: one row per landmark per frame.

```
 frame  type        landmark_index     x      y
 20     right_hand  0                  0.46   0.71    <- wrist of the right hand
 20     right_hand  8                  0.52   0.48    <- tip of the index finger
 20     left_hand   0                  NaN    NaN     <- left hand not seen in this frame
 20     pose        11                 0.62   0.80    <- shoulder
 20     pose        12                 0.38   0.80    <- other shoulder
 21     ...
```

```python
from sign_translator.preprocessing import preprocess_clip

features = preprocess_clip(clip, mirror=False)
features.shape   # (32, 84): 32 frames x (right hand 21 x (x, y) + left hand 21 x (x, y))
```

What happens inside, in order:
1. Keep x and y (z is dropped).
2. Put frames in order; fill missing frame numbers.
3. Fill frames where a hand wasn't seen from the frames around it
   (a hand never seen in the whole clip becomes all zeros).
4. If `mirror=True`, flip left and right (see "Left-handed signers" below).
5. Measure everything relative to the shoulders: the point between the shoulders becomes
   (0, 0) and one shoulder-width becomes 1. With shoulders at x = 0.38 and 0.62
   (middle 0.50, width 0.24), the wrist at x = 0.46 becomes (0.46 − 0.50) / 0.24 = **−0.17**.
   So it doesn't matter how far the person stands from the camera.
6. Pick 32 evenly spaced frames, so every clip has the same length.
7. Output right hand then left hand: 84 numbers per frame, no NaN.

## Building the training data

1. Run **part 1** of `notebooks/02_preprocessing_checks.ipynb`: it checks `preprocess_clip`
   on made-up clips. Don't build if it fails.
2. Run `notebooks/02_preprocessing.ipynb` top to bottom.
   - For a quick trial, set `LIMIT = 3000` and `OUT` to another folder in the setup cell.
   - With `LIMIT = None` it builds the full dataset into `data/processed/` (about 10 minutes,
     under 1 GB on disk; it never loads the whole 2.3 GB file into memory).
3. Run **part 2** of `notebooks/02_preprocessing_checks.ipynb`: it checks the built files
   (shapes, labels per split, mirrored signers, x/y ranges, no NaN).

## Training the model

Run `notebooks/03_training.ipynb` top to bottom (roughly an hour at most on a laptop CPU).
1. **3-fold CV inside train** (split by signer): shows how well the model does on signers it
   has never seen, and how many epochs it needs (early stopping).
2. **Retrain one final model on 100% of train** for that average number of epochs.
3. **Test it once** on the test signers, and save it to `models/final/`.

It uses standard settings, with **no hyperparameter tuning**: 2 LSTM layers × 128, dropout 0.3,
batch 256, up to 60 epochs with early stopping (30 was too few: the first run, about 43% on
validation, was still improving at epoch 29). On top of that, four standard improvements:

- **Data augmentation** (training only): every clip is randomly rotated (about ±11°), resized
  (±10%) and shifted a little, so the model learns the sign, not one person's exact position.
- **Motion features** (in `model.py`): besides the points, the model sees how far each point
  moved since the previous frame.
- **Whole-clip output** (in `model.py`): the model averages over all 32 frames instead of
  using only the last frame.
- **Training tweaks:** AdamW (weight decay 0.01), learning rate 0.001 slowly lowered over the
  epochs (cosine), and label smoothing 0.1.

Train this first; tune only if its accuracy isn't good enough.

### Optional: hyperparameter tuning (after the first result)

Change **one** setting at a time, retrain, and compare the **mean validation accuracy over
the 3 folds**:

| Setting | Try | When it helps |
|---|---|---|
| `hidden` (model size) | 128 → 256 | the model seems too simple (train and validation accuracy both low) |
| `dropout` | 0.3 → 0.5 | train accuracy is much higher than validation (the model memorizes) |
| learning rate | 0.001 → 0.0003 | validation accuracy jumps around instead of rising smoothly |

Pick settings using **validation accuracy only**. The test signers are only for the final
number: if they're used to choose settings, the test score is no longer honest. Each try
costs up to about 45 minutes, so keep it to a few. A small table comparing 2–3 settings is
a nice extra for the report.

## Running the live app (demo)

```bash
pip install -r requirements.txt
python scripts/live_app.py            # --camera 1 for another webcam, --all-words for all 250 signs
```

Sign one word, then **lower your hands**: the word appears. **SPACE** turns the words into a
sentence, **C** clears, **M** mirrors (left-handed), **Q** quits. The first start downloads the
MediaPipe holistic model (~14 MB) into `models/mediapipe/` (git-ignored).

- **Demo vocabulary** (`DEMO_WORDS` in `config.py`): the app only chooses between 20 words you
  can build sentences with: hello, bye, thank you, no, who, I/my, mom, dad, hungry, thirsty, sad,
  drink, see, water, food, ice cream, home, TV, now, tomorrow. They're the sentence-friendly
  signs the final model recognises best on the test signers; pairs it confuses (please ↔ I/my,
  happy ↔ thank you) were left out. Among these 20 words it's right 93.6% of the time on the test
  signers (the 62% test accuracy is over all 250 signs).
- **Confidence threshold** (`CONFIDENCE_THRESHOLD = 0.30`): below it the app says "not sure"
  instead of guessing. Label smoothing 0.1 trained the model to aim for ~0.90, not 1.0, on the
  right sign, so a threshold near 0.9 would hide most correct answers. On the test signers, 0.30
  shows a word for 75% of signs, and 99% of those words are right.
- **Sentences** (SPACE): the app asks **Gemini** first (best sentences; needs internet and a free
  key from https://aistudio.google.com — put it in `.env` as `GEMINI_API_KEY=...`, see
  `.env.example`). If Gemini can't be reached it uses **Ollama** locally (`ollama pull llama3.2:1b`,
  keep Ollama running), and if neither works it shows the plain words. The terminal prints which
  one was used (`[sentence] Gemini: ...`).
- **Example sentences** (sign these words in order): *I/my · hungry · ice cream*;
  *mom · drink · water*; *tomorrow · I/my · see · dad*; *hello · thank you · bye*;
  *who · home · now*; *I/my · thirsty · drink · water · now*.
- **Tips:** good light, plain background, upper body and both hands in view, sign at a normal
  pace and drop your hands between words.

## Who decides what

### The person using the app

Only one setting, in `src/sign_translator/config.py`:

| Setting | When to change it | Example |
|---|---|---|
| `LEFT_HANDED` | You sign with your left hand as the main hand | `LEFT_HANDED = True` |

Nothing else needs to change for a new user. The model doesn't need retraining.

### The programmer

These are design decisions. Changing any of them means **rebuilding `data/processed/`
and retraining the model**, because the model only understands input made the same way.
They're recorded with dates in `CLAUDE.md` → Decisions.

| Setting / decision | Current value | Example of what it means |
|---|---|---|
| `FRAMES` | 32 | every clip, short or long, becomes 32 frames |
| `N_FEATURES` | 84 | 2 hands × 21 points × (x, y) per frame |
| `DATASET_FPS` | 20 | the dataset was recorded at ~20 frames per second, so the live app should feed MediaPipe ~20 fps; a 1.5-second sign is then ~30 frames, like in training |
| Normalization | shoulders | wrist at x = 0.46 → −0.17 (see the example above) |
| Left-handed rule (dataset) | > 50% of a signer's clips | see below |
| Test split | ~4 signers, ~20% of clips, by signer | a person in test never appears in training, so test accuracy shows how the model does on **new** people |

Rules every programmer follows (from `CLAUDE.md`): preprocessing lives only in
`preprocess_clip` (never copy it), splits are always by signer, and `data/` and `.env`
are never committed. Models aren't committed either, except the one final model in
`models/final/` (with its label map), so anyone can run the webcam app without
downloading the dataset or training.

## Left-handed signers

Most signers use their right hand as the main (dominant) hand; some use their left.
So the model only has to learn one version of each sign, we **mirror** left-handed
signing so the main hand always ends up in the "right hand" slots.

Mirroring does two things:
- flips the picture left to right: x → 1 − x (a point at x = 0.30 moves to x = 0.70);
- swaps the hands: what was the left hand is now stored as the right hand.

**In the training data** this is decided automatically per signer: if the left hand shows
up in more frames than the right in more than half of a signer's clips, all of that
signer's clips are mirrored. Example from the exploration sample: signer 16069 had more
left-hand frames in 100% of their clips, so they're mirrored; signer 2044 had 0%, so they're not.
The notebook prints the full list when it runs.

**In the live app** the person using it says which hand they sign with:

```python
# src/sign_translator/config.py
LEFT_HANDED = True    # I sign with my left hand

# the live app then calls
features = preprocess_clip(clip, mirror=LEFT_HANDED)
```

A left-handed user signing "drink" with their left hand then gives the model the same
kind of input as a right-handed signer signing "drink" with their right hand.
