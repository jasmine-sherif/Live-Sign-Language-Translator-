"""The ONE shared preprocessing function (CLAUDE.md rule 4).

Used for training data AND by the live webcam app.
It only looks at the single clip it is given: no dataset-wide statistics, no signer IDs.
"""

import warnings

import numpy as np
import pandas as pd

from .config import FRAMES, HAND_POINTS, LEFT_SHOULDER, MIN_SHOULDER_WIDTH, RIGHT_SHOULDER

HANDS = ("left_hand", "right_hand")
REQUIRED_COLUMNS = ["frame", "type", "landmark_index", "x", "y"]


def preprocess_clip(clip: pd.DataFrame, mirror: bool = False, n_frames: int = FRAMES) -> np.ndarray:
    """Turn one clip's raw landmarks into a model-ready array.

    Args:
        clip: one clip, one row per landmark per frame, with columns
            frame, type, landmark_index, x, y (z and other columns are ignored).
            Needs the left_hand / right_hand rows and pose rows 11 and 12 (shoulders);
            other pose rows are ignored. NaN x/y = "not detected in that frame".
        mirror: flip left/right (for left-handed signers), so the dominant hand
            ends up in the right-hand slots.
        n_frames: output length (default config.FRAMES).

    Returns:
        float32 array, shape (n_frames, 84): per frame the right hand's 21 (x, y) pairs,
        then the left hand's 21 (x, y) pairs, in shoulder units. No NaN.

    Raises:
        ValueError: empty clip, or the shoulders can't be used for normalization
            (never detected, or shoulder width < config.MIN_SHOULDER_WIDTH).
    """
    clip = clip.loc[:, REQUIRED_COLUMNS]    # 1. x and y only; z is dropped
    if clip.empty:
        raise ValueError("empty clip")

    # 2. Frame order: real frame numbers, sorted. Gaps become extra frames (all NaN here),
    #    which step 3 fills by interpolation; the shoulder median (step 5) ignores them.
    frame = clip["frame"].to_numpy(np.int64)
    first = frame.min()
    n_time = int(frame.max() - first + 1)
    pos = frame - first
    kind = clip["type"].astype(str).to_numpy()
    idx = np.asarray(clip["landmark_index"], dtype=np.int64)
    xy = clip[["x", "y"]].to_numpy(np.float64)

    hands = {}
    for name in HANDS:
        m = (kind == name) & (idx >= 0) & (idx < HAND_POINTS)
        grid = np.full((n_time, HAND_POINTS, 2), np.nan)
        grid[pos[m], idx[m]] = xy[m]
        hands[name] = grid

    shoulders = np.full((n_time, 2, 2), np.nan)   # slot 0 = landmark 11, slot 1 = landmark 12
    for slot, point in enumerate((LEFT_SHOULDER, RIGHT_SHOULDER)):
        m = (kind == "pose") & (idx == point)
        shoulders[pos[m], slot] = xy[m]

    # 3. Missing hands: interpolate over time; ends copy the nearest detected frame.
    #    A hand never detected stays NaN for now and becomes exactly 0 at the end.
    left = _fill_over_time(hands["left_hand"])
    right = _fill_over_time(hands["right_hand"])

    # 4. Mirror: x -> 1 - x for every point (shoulders too) and swap the hand slots.
    if mirror:
        left, right, shoulders = mirror_landmarks(left, right, shoulders)

    # 5. Normalize with the clip's median shoulder positions.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # "All-NaN slice"
        shoulder_a = np.nanmedian(shoulders[:, 0], axis=0)
        shoulder_b = np.nanmedian(shoulders[:, 1], axis=0)
    width = float(np.linalg.norm(shoulder_a - shoulder_b))
    if not np.isfinite(width) or width < MIN_SHOULDER_WIDTH:
        raise ValueError(f"cannot normalize: shoulder width is {width}")
    mid = (shoulder_a + shoulder_b) / 2
    left = (left - mid) / width
    right = (right - mid) / width

    # 6. Resample to n_frames evenly spaced frames (rounded to the nearest frame).
    take = np.rint(np.linspace(0, n_time - 1, n_frames)).astype(np.int64)
    left, right = left[take], right[take]

    # 7. Output: right hand then left hand, 21 x (x, y) each. Never-detected hands -> 0.
    out = np.concatenate([right.reshape(n_frames, -1), left.reshape(n_frames, -1)], axis=1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def mirror_landmarks(left: np.ndarray, right: np.ndarray, shoulders: np.ndarray):
    """Mirror one clip: x -> 1 - x for every point, swap the two hands and the two shoulders.

    Arrays are (time, points, 2) with (x, y) in the last axis. Applying it twice gives
    back the input. Returns (new_left, new_right, new_shoulders).
    """
    def flip(a):
        out = a.copy()
        out[..., 0] = 1.0 - out[..., 0]
        return out

    return flip(right), flip(left), flip(shoulders)[:, ::-1]


def _fill_over_time(hand: np.ndarray) -> np.ndarray:
    """Fill NaN frames of one hand (time, 21, 2) by linear interpolation over time.

    Before the first / after the last detection: copy the nearest detected frame
    (np.interp does this). A point never detected in the clip stays NaN.
    """
    n_time = hand.shape[0]
    flat = hand.reshape(n_time, -1).copy()
    t = np.arange(n_time)
    for j in range(flat.shape[1]):
        seen = ~np.isnan(flat[:, j])
        if seen.any() and not seen.all():
            flat[:, j] = np.interp(t, t[seen], flat[seen, j])
    return flat.reshape(hand.shape)
