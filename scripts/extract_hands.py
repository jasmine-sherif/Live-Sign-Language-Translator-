"""Make a small hands + pose copy of the Kaggle "asl-signs" data.

Run this INSIDE a Kaggle Notebook that has the asl-signs competition data
attached (see README, "Getting the data"). It does not need a Kaggle token.

What it does (a lossless subset, NOT preprocessing):
  - reads every landmark parquet file listed in train.csv
  - keeps only the left_hand, right_hand and pose landmarks (drops the 468 face points)
  - keeps every frame, and keeps x, y, z exactly as they are (NaNs included)
  - drops the redundant text column row_id
  - writes everything into one parquet file, plus train.csv and the label map

Output (in /kaggle/working/asl-signs-hands/ by default):
  landmarks.parquet                   columns: sequence_id, frame, type, landmark_index, x, y, z
  train.csv                           unchanged copy (path, participant_id, sequence_id, sign)
  sign_to_prediction_index_map.json   unchanged copy

Usage in a Kaggle Notebook cell:
  !python extract_hands.py
  !python extract_hands.py --limit 200   # quick test on 200 sequences first
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEEP_TYPES = ["left_hand", "right_hand", "pose"]

SCHEMA = pa.schema([
    ("sequence_id", pa.int64()),
    ("frame", pa.int16()),
    ("type", pa.dictionary(pa.int8(), pa.string())),
    ("landmark_index", pa.int16()),
    ("x", pa.float32()),
    ("y", pa.float32()),
    ("z", pa.float32()),
])


def find_input_dir() -> Path:
    """Find the folder containing the competition's train.csv under /kaggle/input."""
    root = Path("/kaggle/input")
    for csv in root.rglob("train.csv"):
        if (csv.parent / "train_landmark_files").is_dir():
            return csv.parent
    sys.exit(
        "ERROR: could not find the asl-signs data under /kaggle/input.\n"
        "In the notebook, click 'Add Input' and add the 'asl-signs' competition."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hands + pose from asl-signs.")
    parser.add_argument("--input", type=Path, help="folder with train.csv (auto-detected on Kaggle)")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/asl-signs-hands"))
    parser.add_argument("--limit", type=int, help="only process the first N sequences (for testing)")
    args = parser.parse_args()

    in_dir = args.input or find_input_dir()
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(in_dir / "train.csv")
    if args.limit:
        train = train.head(args.limit)
    print(f"Input:  {in_dir}")
    print(f"Output: {out_dir}")
    print(f"Sequences to process: {len(train)}")

    out_file = out_dir / "landmarks.parquet"
    writer = pq.ParquetWriter(out_file, SCHEMA, compression="zstd")
    batch: list[pd.DataFrame] = []
    start = time.time()

    def flush() -> None:
        if batch:
            df = pd.concat(batch, ignore_index=True)
            writer.write_table(pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False))
            batch.clear()

    for i, (rel_path, seq_id) in enumerate(zip(train["path"], train["sequence_id"]), 1):
        df = pd.read_parquet(
            in_dir / rel_path,
            columns=["frame", "type", "landmark_index", "x", "y", "z"],
        )
        df = df[df["type"].isin(KEEP_TYPES)]
        df.insert(0, "sequence_id", seq_id)
        batch.append(df)
        if i % 1000 == 0:
            flush()
            elapsed = time.time() - start
            eta = elapsed / i * (len(train) - i)
            print(f"  {i}/{len(train)} sequences  ({elapsed/60:.1f} min, ~{eta/60:.0f} min left)", flush=True)

    flush()
    writer.close()

    shutil.copy(in_dir / "train.csv", out_dir / "train.csv")
    shutil.copy(in_dir / "sign_to_prediction_index_map.json", out_dir / "sign_to_prediction_index_map.json")

    size_gb = out_file.stat().st_size / 1e9
    print(f"Done in {(time.time() - start)/60:.1f} min. landmarks.parquet is {size_gb:.2f} GB.")


if __name__ == "__main__":
    main()
