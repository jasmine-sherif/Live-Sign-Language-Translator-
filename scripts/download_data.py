"""Download the Kaggle "asl-signs" competition data into data/asl-signs/.

Usage (from the project root, with the venv active):
    python scripts/download_data.py

Requires KAGGLE_API_TOKEN in a .env file at the project root
(copy .env.example to .env and paste your token in).
The token is never printed.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import NoReturn

from dotenv import load_dotenv

COMPETITION = "asl-signs"
RULES_URL = "https://www.kaggle.com/competitions/asl-signs/data"
TOKEN_URL = "https://www.kaggle.com/settings/api"
PLACEHOLDER = "paste_your_KGAT_token_here"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TARGET_DIR = DATA_DIR / COMPETITION
ZIP_PATH = DATA_DIR / f"{COMPETITION}.zip"


def fail(message: str) -> NoReturn:
    print(f"\nERROR: {message}\n", file=sys.stderr)
    sys.exit(1)


def check_token() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token or token == PLACEHOLDER:
        fail(
            "KAGGLE_API_TOKEN is not set.\n"
            "  1. Copy .env.example to .env in the project root.\n"
            f"  2. Generate a token at {TOKEN_URL}\n"
            "  3. Paste it into .env as KAGGLE_API_TOKEN=<your token>"
        )


def kaggle_command() -> list[str]:
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    # Fall back to the module inside the current Python environment.
    return [sys.executable, "-m", "kaggle.cli"]


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cmd = kaggle_command() + [
        "competitions", "download", "-c", COMPETITION, "-p", str(DATA_DIR),
    ]
    print(f"Downloading '{COMPETITION}' into {DATA_DIR} (this is several GB)...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        fail("Kaggle CLI not found. Run: pip install -r requirements.txt")

    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        lowered = output.lower()
        if "403" in output or "forbidden" in lowered or "rules" in lowered:
            fail(
                "Kaggle refused the download.\n"
                f"Accept the competition rules at {RULES_URL}\n"
                "(click 'Late Submission' / 'Join Competition'), then run this script again."
            )
        if "401" in output or "unauthorized" in lowered:
            fail(
                "Kaggle rejected the token (401 Unauthorized).\n"
                f"Generate a new token at {TOKEN_URL} and update .env."
            )
        print(output, file=sys.stderr)
        fail("Kaggle download failed (see output above).")

    if not ZIP_PATH.exists():
        print(output)
        fail(f"Download finished but {ZIP_PATH.name} was not found in {DATA_DIR}.")


def extract() -> None:
    print(f"Extracting {ZIP_PATH.name} into {TARGET_DIR} ...")
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(TARGET_DIR)
    except zipfile.BadZipFile:
        fail(f"{ZIP_PATH.name} is corrupted. Delete it and run this script again.")
    # Free disk space once extraction succeeded.
    ZIP_PATH.unlink()
    print(f"Done. Data is in {TARGET_DIR}")


def main() -> None:
    check_token()
    if (TARGET_DIR / "train.csv").exists():
        print(f"Data already present in {TARGET_DIR}; nothing to do.")
        return
    if not ZIP_PATH.exists():
        download()
    else:
        print(f"Found existing {ZIP_PATH.name}; skipping download.")
    extract()


if __name__ == "__main__":
    main()
