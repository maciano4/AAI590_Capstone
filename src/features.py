"""Feature extraction used by the models (MFCC stats, log-Mel) and by the EDA."""
import os

import librosa
import numpy as np
import pandas as pd

from . import config


def extract_mfcc(path, sr=config.SAMPLE_RATE, duration=config.DURATION, n_mfcc=config.N_MFCC):
    """80-dim MLP input: mean and std over time of 40 MFCCs (2048-sample frames, hop 512)."""
    try:
        y, sr = librosa.load(path, sr=sr, duration=duration)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    except Exception:
        # A failed load yields an all-zero vector (no files failed after cleaning).
        return np.zeros(n_mfcc * 2)


def extract_melspec(path, sr=config.SAMPLE_RATE, duration=config.DURATION,
                    n_mels=config.N_MELS, max_len=config.MAX_LEN):
    """128 x 130 log-Mel spectrogram (dB), right-zero-padded or cropped to 130 frames."""
    try:
        y, sr = librosa.load(path, sr=sr, duration=duration)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        if log_mel.shape[1] < max_len:
            log_mel = np.pad(log_mel, ((0, 0), (0, max_len - log_mel.shape[1])))
        else:
            log_mel = log_mel[:, :max_len]
        return log_mel
    except Exception:
        return np.zeros((n_mels, max_len))


def extract_acoustic_features(path, sr=config.SAMPLE_RATE):
    """Expanded interpretable acoustic feature set used in the EDA (notebook 02)."""
    y, sr = librosa.load(path, sr=sr, duration=config.DURATION)
    rms = librosa.feature.rms(y=y)[0]                                   # energy
    f0, _, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr)                # pitch (F0)
    f0_clean = f0[~np.isnan(f0)]                                        # voiced frames only
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)                    # 12 pitch classes
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)            # 7 bands
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats = {
        "duration": len(y) / sr,
        "rms_mean": rms.mean(), "rms_std": rms.std(),
        "f0_mean": f0_clean.mean() if len(f0_clean) > 0 else np.nan,
        "f0_std": f0_clean.std() if len(f0_clean) > 0 else np.nan,
        "centroid_mean": cent.mean(), "bandwidth_mean": bw.mean(),
        "rolloff_mean": rolloff.mean(), "zcr_mean": zcr.mean(),
        "chroma_mean": chroma.mean(), "contrast_mean": contrast.mean(),
        "mfcc1_mean": mfcc[0].mean(), "mfcc2_mean": mfcc[1].mean(), "mfcc3_mean": mfcc[2].mean(),
    }
    # Cast to Python floats (librosa returns float32) for clean tables.
    return {k: float(v) for k, v in feats.items()}


def save_feature_cache(df: pd.DataFrame, path=config.FEATURES_NPZ):
    """Save the per-file MFCC vectors and log-Mel spectrograms keyed by filename."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, basename=df["basename"].values,
                        mfcc=np.stack(df["mfcc"].values).astype(np.float32),
                        melspec=np.stack(df["melspec"].values).astype(np.float32))


def load_feature_cache(df: pd.DataFrame, path=config.FEATURES_NPZ) -> pd.DataFrame:
    """Attach cached features to `df` (rows matched on filename).

    If the cache is missing (e.g. notebook 03 was not run yet) the features
    are extracted from audio and the cache is written.
    """
    df = df.copy()
    if not os.path.exists(path):
        print("Feature cache not found - extracting features (a few minutes)...")
        df["mfcc"] = df["path"].apply(extract_mfcc)
        df["melspec"] = df["path"].apply(extract_melspec)
        save_feature_cache(df, path)
        return df
    cache = np.load(path, allow_pickle=True)
    idx = {b: i for i, b in enumerate(cache["basename"])}
    rows = [idx[b] for b in df["basename"]]
    df["mfcc"] = list(cache["mfcc"][rows])
    df["melspec"] = list(cache["melspec"][rows])
    return df
