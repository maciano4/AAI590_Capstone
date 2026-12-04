# data/

This folder is populated when the notebooks run; its contents are git-ignored.

| Path | Created by | Contents |
|---|---|---|
| `raw/ravdess/Actor_01 … Actor_24/` | notebook 01 (`src.data.get_audio_root`) | RAVDESS audio-only speech `.wav` files (1,440 files, ~208 MB zip) |
| `processed/cleaned_ravdess_metadata.csv` | notebook 01 | cleaned metadata, one row per recording (1,437 rows) |
| `processed/acoustic_features.csv` | notebook 02 | expanded acoustic features used in the EDA |
| `processed/features.npz` | notebook 03 | cached model inputs (80-dim MFCC vectors, 128 × 130 log-Mel spectrograms) |

To use an existing copy of the dataset, set `RAVDESS_DIR=/path/to/folder/with/Actor_XX` before running the notebooks.
Dataset: Livingstone & Russo (2018), CC BY-NC-SA 4.0, https://zenodo.org/record/1188976
