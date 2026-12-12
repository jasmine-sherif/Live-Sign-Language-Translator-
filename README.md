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
