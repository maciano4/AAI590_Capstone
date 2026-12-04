"""Project-wide configuration: paths, audio constants and reproducibility helpers.

All paths are resolved relative to the repository root so the notebooks run
unchanged on a local machine or in Google Colab (after cloning the repo).
"""
import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Repository root = parent of this src/ folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # audio goes here (git-ignored)
PROCESSED_DIR = DATA_DIR / "processed"     # cleaned metadata + feature cache (git-ignored)
MODELS_DIR = PROJECT_ROOT / "models"       # trained Keras models (git-ignored)
RESULTS_DIR = PROJECT_ROOT / "results"     # metrics tables / predictions (committed)
FIGURES_DIR = RESULTS_DIR / "figures"      # figures used in the report (committed)

# Default local location of the extracted RAVDESS speech audio (Actor_01 ... Actor_24).
LOCAL_AUDIO_DIR = RAW_DIR / "ravdess"

# Cleaned metadata written by notebook 01 and read by every later notebook.
METADATA_CSV = PROCESSED_DIR / "cleaned_ravdess_metadata.csv"
# Cached model-input features written by notebook 03 (re-used by 04 and 05).
FEATURES_NPZ = PROCESSED_DIR / "features.npz"

# ---------------------------------------------------------------------------
# Dataset / audio constants (identical to the values used in the paper)
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "uwrfkaggler/ravdess-emotional-speech-audio"
ZENODO_URL = ("https://zenodo.org/records/1188976/files/"
              "Audio_Speech_Actors_01-24.zip?download=1")

SAMPLE_RATE = 22050   # resample from 48 kHz to 22.05 kHz
DURATION = 3          # seconds of audio loaded per clip
N_MFCC = 40           # MFCC coefficients -> 80-dim mean+std vector for the MLP
N_MELS = 128          # Mel bins for the log-Mel spectrogram
MAX_LEN = 130         # spectrogram frames (pad / crop) -> 128 x 130 input

# Speaker-independent protocol: actors 21-24 are NEVER used for training,
# model selection or hyperparameter tuning.
TEST_ACTORS = [21, 22, 23, 24]
# Speaker-grouped validation actors used ONLY for hyperparameter tuning (notebook 04).
VAL_ACTORS = [17, 18, 19, 20]

SEED = 42


def ensure_dirs():
    """Create the output folders if they do not exist yet."""
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED):
    """Seed Python, NumPy and TensorFlow so runs are repeatable on the same machine."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)  # also seeds TensorFlow
    except ImportError:  # TensorFlow not needed for the data/EDA notebooks
        pass
