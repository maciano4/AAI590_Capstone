"""Dataset acquisition, metadata parsing, cleaning and speaker-independent splits."""
import glob
import os
import urllib.request
import zipfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from . import config

# RAVDESS filename field 3 -> emotion label.
EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def _has_actor_dirs(path) -> bool:
    """True if `path` contains RAVDESS-style Actor_XX folders."""
    return path is not None and os.path.isdir(path) and any(
        d.startswith("Actor_") for d in os.listdir(path))


def _download_from_zenodo(dest: Path) -> Path:
    """Download and extract the official speech zip from Zenodo (no login needed)."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest.parent / "Audio_Speech_Actors_01-24.zip"
    if not zip_path.exists():
        print("Downloading RAVDESS speech audio from Zenodo (~208 MB)...")
        urllib.request.urlretrieve(config.ZENODO_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


def get_audio_root(download: bool = True) -> str:
    """Return a folder containing the RAVDESS Actor_XX directories.

    Search order (first hit wins):
      1. the RAVDESS_DIR environment variable,
      2. the local data/raw/ravdess folder,
      3. kagglehub (the source used in the original Colab notebooks),
      4. direct download from Zenodo into data/raw/ravdess.
    Google Drive is NOT required.
    """
    env_dir = os.environ.get("RAVDESS_DIR")
    if _has_actor_dirs(env_dir):
        return env_dir
    if _has_actor_dirs(config.LOCAL_AUDIO_DIR):
        return str(config.LOCAL_AUDIO_DIR)
    if not download:
        raise FileNotFoundError("RAVDESS audio not found; set RAVDESS_DIR or run notebook 01.")
    try:
        import kagglehub
        path = kagglehub.dataset_download(config.KAGGLE_DATASET)
        if _has_actor_dirs(path):
            return path
    except Exception as exc:  # no kagglehub / no network / no credentials
        print(f"kagglehub download unavailable ({exc}); falling back to Zenodo.")
    return str(_download_from_zenodo(config.LOCAL_AUDIO_DIR))


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def parse(filepath: str) -> dict:
    """Parse a RAVDESS filename (modality-channel-emotion-intensity-statement-repetition-actor)."""
    parts = os.path.basename(filepath).split("-")
    actor = int(parts[6].split(".")[0])
    return {
        "path": filepath,
        "emotion": EMOTIONS[parts[2]],
        "intensity": "normal" if parts[3] == "01" else "strong",
        "statement": parts[4],
        "repetition": int(parts[5]),
        "actor": actor,
        "gender": "male" if actor % 2 == 1 else "female",  # odd actors are male
    }


def build_metadata(audio_root: str) -> pd.DataFrame:
    """Recursively find every .wav under `audio_root` and parse its metadata."""
    files = sorted(glob.glob(os.path.join(audio_root, "**", "*.wav"), recursive=True))
    return pd.DataFrame([parse(f) for f in files])


def is_readable(path: str) -> bool:
    """True if librosa can decode at least one second of non-empty audio."""
    try:
        y, _ = librosa.load(path, sr=None, duration=1)
        return len(y) > 0
    except Exception:
        return False


def get_duration(path: str) -> float:
    """Clip duration in seconds at the native sample rate (NaN if unreadable)."""
    try:
        y, sr = librosa.load(path, sr=None)
        return len(y) / sr
    except Exception:
        return np.nan


def rebuild_path(basename: str, root: str) -> str:
    """Rebuild an absolute audio path from a filename (paths differ between machines)."""
    actor_num = int(basename.split("-")[-1].split(".")[0])
    return os.path.join(root, f"Actor_{actor_num:02d}", basename)


def load_clean_metadata(audio_root: str = None) -> pd.DataFrame:
    """Load the cleaned metadata CSV from notebook 01 and point paths at local audio."""
    df = pd.read_csv(config.METADATA_CSV, dtype={"statement": str})
    root = audio_root or get_audio_root()
    df["path"] = df["basename"].apply(lambda b: rebuild_path(b, root))
    return df


# ---------------------------------------------------------------------------
# Speaker-independent splits
# ---------------------------------------------------------------------------
def speaker_split(df: pd.DataFrame, test_actors=None):
    """Split into development (train) and held-out test speakers (default actors 21-24)."""
    test_actors = test_actors or config.TEST_ACTORS
    train_df = df[~df["actor"].isin(test_actors)].reset_index(drop=True)
    test_df = df[df["actor"].isin(test_actors)].reset_index(drop=True)
    return train_df, test_df
