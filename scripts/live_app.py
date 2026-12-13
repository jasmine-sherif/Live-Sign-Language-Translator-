"""Live ASL translator: webcam -> MediaPipe Holistic -> preprocess_clip -> SignLSTM -> words -> sentence.

Run from the project root:   python scripts/live_app.py
Sign one word, then lower your hands: the word appears. Keys:
    SPACE  turn the words into a sentence (Gemini; Ollama if offline; else plain words)
    C      clear        M  mirror on/off (left-handed)        Q  quit
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sign_translator import config as C
from sign_translator.model import load_model
from sign_translator.preprocessing import preprocess_clip

HOLISTIC_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
                "holistic_landmarker/float16/latest/holistic_landmarker.task")
END_AFTER = 6          # frames without a hand (~0.3 s) = the sign is over
MIN_SIGN_FRAMES = 6    # ignore shorter blips
MAX_SIGN_FRAMES = 80   # ~4 s: classify anyway if the hands never go down
# Signing area: a hand counts only when its wrist is at most this many shoulder-widths below the
# shoulders. In the training clips the hand is already in place (95% start at <= 0.43), so the hand
# rising into view and dropping away must not be recorded. Drawn as a line on screen.
SIGNING_ZONE = 0.5
RECORDINGS = C.DATA_DIR / "live_signs"   # every live sign is saved here (git-ignored), to check the app
NICE = {"minemy": "I/my", "thankyou": "thank you", "icecream": "ice cream",
        "hesheit": "he/she/it", "weus": "we/us", "haveto": "have to"}
COLUMNS = ["frame", "type", "landmark_index", "x", "y"]


def nice(word: str) -> str:
    return NICE.get(word, word)


def points(landmarks):
    """MediaPipe landmark list -> list of (x, y), or None if not detected."""
    if not landmarks:
        return None
    if isinstance(landmarks[0], (list, tuple)):      # some versions nest one list per person
        landmarks = landmarks[0]
    return [(p.x, p.y) for p in landmarks]


def frame_rows(result, frame_no, y_scale):
    """One frame of MediaPipe output -> rows in the dataset's format (hands + shoulders).

    y_scale converts the webcam's image shape to the training videos' shape (see DATASET_ASPECT):
    without it, up-down movements look stretched and the model barely recognizes them.
    """
    rows = []
    for kind, lms in (("left_hand", result.left_hand_landmarks), ("right_hand", result.right_hand_landmarks)):
        pts = points(lms) or [(np.nan, np.nan)] * C.HAND_POINTS
        rows += [(frame_no, kind, i, x, y * y_scale) for i, (x, y) in enumerate(pts)]
    pose = points(result.pose_landmarks)
    for i in (C.LEFT_SHOULDER, C.RIGHT_SHOULDER):
        x, y = pose[i] if pose else (np.nan, np.nan)
        rows.append((frame_no, "pose", i, x, y * y_scale))
    return rows


def signing_line(result, y_scale):
    """Image height (0-1) of the bottom of the signing area, or None if the shoulders aren't seen."""
    pose = points(result.pose_landmarks)
    if not pose:
        return None
    (lx, ly), (rx, ry) = pose[C.LEFT_SHOULDER], pose[C.RIGHT_SHOULDER]
    width = abs(lx - rx)
    if width < C.MIN_SHOULDER_WIDTH:
        return None
    return (ly + ry) / 2 + SIGNING_ZONE * width / y_scale


def hand_in_zone(result, line):
    """True if a hand is seen and (when the shoulders are known) its wrist is inside the signing area."""
    wrists = [pts[0][1] for pts in (points(result.left_hand_landmarks), points(result.right_hand_landmarks)) if pts]
    if not wrists:
        return False
    return line is None or min(wrists) <= line


def save_recording(rows, word):
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + f"_{word or 'unsure'}.csv"
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(RECORDINGS / name, index=False)


class Translator:
    def __init__(self, all_words: bool):
        self.model = load_model(C.FINAL_MODEL)
        label_map = json.loads(C.FINAL_LABEL_MAP.read_text())
        self.words = {v: k for k, v in label_map.items()}
        vocab = list(label_map) if all_words or not C.DEMO_WORDS else C.DEMO_WORDS
        self.vocab_ids = torch.tensor([label_map[w] for w in vocab])

    def classify(self, rows, mirror):
        """Rows of one sign -> (word or None, probability). Same preprocessing as training."""
        x = preprocess_clip(pd.DataFrame(rows, columns=COLUMNS), mirror=mirror)
        with torch.no_grad():
            probs = self.model(torch.from_numpy(x)[None]).softmax(1)[0]
        p = probs[self.vocab_ids]
        top = p.topk(3)
        self.top3 = ", ".join(f"{nice(self.words[int(self.vocab_ids[i])])} {v:.0%}"
                              for v, i in zip(top.values, top.indices))
        best = int(self.vocab_ids[p.argmax()])
        conf = float(p.max())
        return (self.words[best] if conf >= C.CONFIDENCE_THRESHOLD else None), conf


GREETINGS = {"hello", "thankyou", "bye", "no"}   # the small model garbles these; written directly


def clean_reply(text, n_words):
    """Keep only the sentence(s): drop 'Here are the sentences:' lines, numbering and extras."""
    lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip().strip('"') for line in text.splitlines()]
    lines = [line for line in lines if line and not line.endswith(":")]
    return " ".join(lines[:1 if n_words <= 2 else 2])


def sentence_prompt(words):
    return ("These words were signed in American Sign Language, in this order: "
            + ", ".join(nice(w) for w in words)
            + ". Write them as one or two very simple, plain English sentences. Use every word and keep "
              "the meaning. Do not add words like 'not', 'really' or 'some', and do not add new ideas. "
              "Reply with the sentences only.")


def post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask_gemini(words):
    """Cloud model: best sentences. Needs internet and GEMINI_API_KEY in .env (the key is never printed)."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key or key.startswith("paste_"):
        raise RuntimeError("no GEMINI_API_KEY in .env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{C.GEMINI_MODEL}:generateContent"
    body = {"contents": [{"parts": [{"text": sentence_prompt(words)}]}],
            # minimal thinking: a one-line answer doesn't need it, and it makes the reply slow
            "generationConfig": {"temperature": 0, "thinkingConfig": {"thinkingLevel": "minimal"}}}
    try:
        reply = post_json(url, body, {"x-goog-api-key": key}, timeout=10)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        del body["generationConfig"]["thinkingConfig"]      # a model without this setting
        reply = post_json(url, body, {"x-goog-api-key": key}, timeout=10)
    parts = reply["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return clean_reply(text, len(words))


def ask_ollama(words):
    """Local backup (no internet). The small model garbles greetings, so those are written directly."""
    if set(words) <= GREETINGS:
        return " ".join(nice(w).capitalize() + "." for w in words)
    body = {"model": C.OLLAMA_MODEL, "prompt": sentence_prompt(words), "stream": False,
            "options": {"temperature": 0}}
    reply = post_json("http://localhost:11434/api/generate", body, {}, timeout=60)
    return clean_reply(reply["response"], len(words))


def make_sentence(words, out):
    """Gemini first, then Ollama, then the plain words. Prints which one was used."""
    for name, ask in (("Gemini", ask_gemini), ("Ollama", ask_ollama)):
        try:
            out["sentence"] = ask(words)
            print(f"[sentence] {name}: {out['sentence']}")
            return
        except urllib.error.HTTPError as e:
            print(f"[sentence] {name} failed: HTTP {e.code} {e.reason}"
                  + ("  (check GEMINI_MODEL in config.py)" if name == "Gemini" and e.code == 404 else ""))
        except Exception as e:
            print(f"[sentence] {name} failed: {type(e).__name__}: {e}")
    out["sentence"] = " ".join(nice(w) for w in words) + "   (no Gemini or Ollama: plain words)"


def get_landmarker():
    if not C.HOLISTIC_MODEL.exists():
        print("downloading the MediaPipe holistic model (~14 MB) ...")
        C.HOLISTIC_MODEL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HOLISTIC_URL, C.HOLISTIC_MODEL)
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(C.HOLISTIC_MODEL)),
        running_mode=vision.RunningMode.VIDEO)
    return vision.HolisticLandmarker.create_from_options(options)


def draw_text(img, text, y, scale=0.8, color=(255, 255, 255)):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    ap.add_argument("--all-words", action="store_true", help="use all 250 signs, not the demo vocabulary")
    args = ap.parse_args()

    load_dotenv(C.PROJECT_ROOT / ".env")   # GEMINI_API_KEY (optional)
    translator = Translator(args.all_words)
    landmarker = get_landmarker()
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        sys.exit(f"cannot open webcam {args.camera}; try --camera 1")

    mirror = C.LEFT_HANDED
    rows, frame_no, missing, hand_frames = [], 0, 0, 0
    words, status, out = [], "Sign above the orange line, then lower your hands below it", {"sentence": ""}
    last_t, t0 = 0.0, time.time()

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        now = time.time()
        if now - last_t >= 1.0 / C.DATASET_FPS:          # feed MediaPipe ~20 fps, like the dataset
            last_t = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb),
                                                 int((now - t0) * 1000))
            y_scale = (frame.shape[0] / frame.shape[1]) / C.DATASET_ASPECT   # 640x480 -> 0.6
            line = signing_line(result, y_scale)
            hand_seen = hand_in_zone(result, line)
            if line is not None and line < 1:
                y_px = int(line * frame.shape[0])
                cv2.line(frame, (0, y_px), (frame.shape[1], y_px), (0, 160, 255), 1)
            for lms in (result.left_hand_landmarks, result.right_hand_landmarks):
                for x, y in points(lms) or []:
                    cv2.circle(frame, (int(x * frame.shape[1]), int(y * frame.shape[0])), 3, (0, 220, 255), -1)

            if hand_seen or rows:
                rows += frame_rows(result, frame_no, y_scale)
                frame_no += 1
                hand_frames += hand_seen
                missing = 0 if hand_seen else missing + 1
                if missing >= END_AFTER or frame_no >= MAX_SIGN_FRAMES:
                    keep = frame_no - missing                       # drop the hand-less tail
                    sign = [r for r in rows if r[0] < keep]
                    if hand_frames < MIN_SIGN_FRAMES:
                        print(f"[sign] ignored: hand seen in only {hand_frames} frames (too short)")
                    else:
                        try:
                            word, conf = translator.classify(sign, mirror)
                            print(f"[sign] {keep} frames, hand in {hand_frames}, mirror {'ON' if mirror else 'off'}"
                                  f" -> top 3: {translator.top3}")
                            save_recording(sign, word)
                            if word:
                                words.append(word)
                                status = f"{nice(word)}  ({conf:.0%})"
                            else:
                                status = f"not sure ({conf:.0%}) - try again"
                        except ValueError:
                            status = "shoulders not visible - step back from the camera"
                            print("[sign] shoulders not visible")
                    rows, frame_no, missing, hand_frames = [], 0, 0, 0

        view = cv2.flip(frame, 1)                           # selfie view
        draw_text(view, ("signing..." if rows else status), 35, 0.9, (0, 255, 255))
        draw_text(view, "Words: " + " ".join(nice(w) for w in words[-12:]), 75)
        draw_text(view, "Sentence: " + out["sentence"], 110, 0.7, (120, 255, 120))
        draw_text(view, f"SPACE sentence | C clear | M mirror {'ON' if mirror else 'off'} | Q quit",
                  view.shape[0] - 15, 0.55)
        cv2.imshow("ASL translator", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            words, out["sentence"] = [], ""
        if key == ord("m"):
            mirror = not mirror
        if key == ord(" ") and words:
            out["sentence"] = "..."
            threading.Thread(target=make_sentence, args=(list(words), out), daemon=True).start()

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
