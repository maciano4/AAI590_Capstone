# Speech Emotion Recognition for Mental Health Monitoring and Customer Service Applications

*RAVDESS speech emotion recognition: MLP vs CNN vs Transformer under a speaker-independent protocol*

**AAI 590 Capstone Project · M.S. Applied Artificial Intelligence, University of San Diego**
Author: Christopher Akeibom Toh

This repository contains the complete code base for a speaker-independent speech emotion recognition (SER) study on
the audio-only speech portion of the Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).
Three models are compared:

1. **MLP** on an 80-dimensional MFCC summary (mean + standard deviation of 40 MFCCs),
2. **CNN** on 128 × 130 log-Mel spectrograms,
3. **Transformer encoder** on the same spectrograms treated as a sequence of 130 frames × 128 Mel bins.

Actors 21–24 are held out for testing and are never used for training, early stopping or hyperparameter tuning.
The hypothesis is that the spectrogram-based deep models outperform the feature-based MLP on unseen speakers.

---

## Rubric → file mapping (Deliverable 2)

| Rubric element | Where it is | PDF export |
|---|---|---|
| Data Cleaning | `notebooks/01_data_cleaning.ipynb` | `pdf/01_data_cleaning.pdf` |
| Exploratory Data Analysis | `notebooks/02_exploratory_data_analysis.ipynb` | `pdf/02_exploratory_data_analysis.pdf` |
| Model/Pipeline Design and Building | `notebooks/03_model_design_and_training.ipynb` (sections 1–4) + `src/features.py`, `src/models.py` | `pdf/03_model_design_and_training.pdf` |
| Model Training | `notebooks/03_model_design_and_training.ipynb` (sections 5–6) | `pdf/03_model_design_and_training.pdf` |
| Model Optimization | `notebooks/04_model_optimization.ipynb` | `pdf/04_model_optimization.pdf` |
| Model/Pipeline Analysis and Discussion | `notebooks/05_model_analysis_and_discussion.ipynb` | `pdf/05_model_analysis_and_discussion.pdf` |

Each notebook starts with a header naming the rubric element it covers. Run them in order; each one reads the outputs of the previous ones.

---

## Repository structure

| Path | Description |
|---|---|
| `README.md` | This file: project summary, file descriptions, how to run, results. |
| `LICENSE` | MIT licence. |
| `requirements.txt` | Python dependencies, with the exact versions used for the committed outputs. |
| `.gitignore` | Keeps audio data, feature caches, trained models and paper drafts out of version control. |
| **`notebooks/`** | |
| `notebooks/01_data_cleaning.ipynb` | Downloads RAVDESS, parses the filename metadata, removes duplicate, unreadable and extreme-duration files (1,440 → 1,437 clips), and saves `data/processed/cleaned_ravdess_metadata.csv`. |
| `notebooks/02_exploratory_data_analysis.ipynb` | Distributions of emotion, intensity, gender, actor, statement and repetition; the missing strong-neutral condition; 13 interpretable acoustic features (energy, pitch, spectral, chroma, contrast, ZCR, MFCC); correlations; features by emotion and intensity; ANOVA and gender/actor effects; example spectrograms. |
| `notebooks/03_model_design_and_training.ipynb` | Feature extraction (MFCC summary, log-Mel spectrogram) and caching; methodology figures; speaker-independent split; model design (builder source code, the manual model-selection notes from the original notebook, and architecture diagrams); training of the three baseline models with the paper's settings; saves models, test predictions and training histories. |
| `notebooks/04_model_optimization.ipynb` | Hyperparameter tuning with speaker-grouped validation (train on actors 1–16, validate on 17–20, test 21–24 untouched). MLP grid search (36 configurations × 2 seeds); CNN and Transformer random searches (8 configurations each, including SpecAugment and regularisation); refits baseline and best configurations on actors 1–20 and evaluates them on the held-out speakers over several seeds. |
| `notebooks/05_model_analysis_and_discussion.ipynb` | Results tables (paper vs re-run vs tuned), per-class classification reports, training curves, confusion matrices, per-class F1, accuracy by intensity and by test speaker, hypothesis check and written discussion. |
| **`src/`** | Commented helper modules imported by the notebooks. |
| `src/__init__.py` | Package description. |
| `src/config.py` | Paths, audio/feature constants (22,050 Hz, 3 s, 40 MFCC, 128 Mel, 130 frames), test/validation actor lists, seeding helper. |
| `src/data.py` | Dataset acquisition (local folder → `RAVDESS_DIR` → kagglehub → Zenodo), filename parsing, cleaning helpers, path rebuilding, speaker-independent split. |
| `src/features.py` | MFCC-summary, log-Mel and expanded acoustic feature extractors; feature-cache save/load. |
| `src/models.py` | Keras builders for the MLP, CNN and Transformer (defaults = paper architectures) and a SpecAugment masking layer. |
| `src/evaluation.py` | Accuracy/macro-F1 helper, training-curve and confusion-matrix plots. |
| **`pdf/`** | PDF exports of the five executed notebooks (required for submission). |
| **`results/`** | Outputs written by the notebooks (committed). |
| `results/baseline_predictions.npz` | Test-set labels and predictions of the three baseline models (notebook 03). |
| `results/baseline_histories.json` | Per-epoch training/validation loss and accuracy of the baseline models (notebook 03). |
| `results/optimization_mlp_search.csv`, `results/optimization_cnn_search.csv`, `results/optimization_transformer_search.csv` | Every candidate configuration with its validation accuracy, validation macro-F1 and best epoch (notebook 04). |
| `results/optimization_summary.csv` | Baseline vs tuned configuration per model: validation and test scores (notebook 04). |
| `results/optimization_results.json` | Full optimization results, including per-seed test scores and predictions (notebook 04). |
| `results/final_results_table.csv` | Combined results table (notebook 05). |
| `results/figures/` | Every figure produced by the notebooks: EDA plots (`eda_*.png`), feature and architecture figures (`example_logmel_spectrograms.png`, `mfcc_aggregation.png`, `*_architecture.png`), tuning plot (`optimization_search.png`), training curves, confusion matrices, per-class F1 and test-result comparison. |
| **`data/`** | `data/README.md` explains the contents. Audio (`data/raw/`) and caches (`data/processed/`) are created by the notebooks and git-ignored. |
| `models/` | Trained `.keras` models written by notebook 03 (git-ignored, created at run time). |

---

## Dataset

RAVDESS (Livingstone & Russo, 2018): 24 professional actors (12 female, 12 male), 8 emotions (neutral, calm, happy, sad,
angry, fearful, disgust, surprised), 2 intensities (neutral has normal intensity only), 2 statements, 2 repetitions:
1,440 speech clips. Licence CC BY-NC-SA 4.0. Source: <https://zenodo.org/record/1188976> (`Audio_Speech_Actors_01-24.zip`),
mirrored on Kaggle as `uwrfkaggler/ravdess-emotional-speech-audio`. The audio is **not** stored in this repository; notebook 01 downloads it.

---

## How to run

**Locally (tested on Python 3.12, CPU only):**
```bash
git clone https://github.com/maciano4/ravdess-speech-emotion-recognition.git
cd ravdess-speech-emotion-recognition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab   # run notebooks/01 → 05 in order
```
To use a copy of RAVDESS you already have, set `RAVDESS_DIR` to the folder containing `Actor_01 … Actor_24`.

**Google Colab:** open any notebook; its first cell installs the audio libraries, clones this repository and works from
the clone. Google Drive is not required.

**Run times on an 8-core CPU:** notebooks 01, 02 and 05 take under a minute each, notebook 03 a few minutes, and notebook 04 (tuning) about 48 minutes.

**Regenerate the PDFs:** `jupyter nbconvert --to webpdf --output-dir pdf notebooks/*.ipynb` (needs `nbconvert[webpdf]` and `playwright install chromium`).

Note: Python 3.13 with numba 0.68 crashed inside `librosa.pyin` (used in notebook 02) on the test machine; Python 3.12 works.

---

## Results (held-out speakers, actors 21–24, 239 clips)

Accuracy / macro-F1. *Paper* = the single unseeded Colab run in the report draft. *Re-run* = notebook 03 in this repo
(seed 42, single run). *Opt. baseline* and *Tuned* = notebook 04: the paper configuration and the tuned configuration,
both refit on actors 1–20 and averaged over seeds (mean ± SD; MLP 5 seeds, CNN and Transformer 3 seeds).

| Model | Paper | Re-run (nb 03) | Opt. baseline (nb 04) | Tuned (nb 04) |
|---|---|---|---|---|
| MLP | 0.397 / 0.361 | 0.410 / 0.395 | 0.415 ± 0.015 / 0.387 ± 0.017 | 0.424 ± 0.024 / 0.407 ± 0.020 |
| CNN | 0.205 / 0.086 | 0.134 / 0.030 | 0.153 ± 0.028 / 0.046 ± 0.023 | 0.437 ± 0.039 / 0.358 ± 0.055 |
| Transformer | 0.326 / 0.298 | 0.360 / 0.331 | 0.365 ± 0.014 / 0.346 ± 0.014 | 0.392 ± 0.019 / 0.339 ± 0.018 |

### Tuned hyperparameters (selected on validation actors 17–20 only)

| Model | Selected configuration | Val macro-F1 (baseline → tuned) | Val accuracy (baseline → tuned) | Test seeds |
|---|---|---|---|---|
| MLP | `{"hidden_units": [512, 256], "dropouts": [0.4, 0.3], "learning_rate": 0.001, "l2": 0.001}` | 0.430 → 0.503 | 0.473 → 0.515 | 5 |
| CNN | `{"spec_augment": true, "learning_rate": 0.0003, "l2": 0.0001, "dropout": 0.4}` | 0.030 → 0.466 | 0.134 → 0.469 | 3 |
| Transformer | `{"spec_augment": true, "learning_rate": 0.001, "dropout": 0.4, "attn_dropout": 0.1}` | 0.219 → 0.382 | 0.255 → 0.444 | 3 |

Single runs of these models vary a lot between random seeds (the CNN in particular sometimes collapses to predicting
one or two classes), so the multi-seed numbers from notebook 04 are the most reliable comparison. See notebook 05 for the discussion.

### Differences from the original Colab notebooks
- The spectrogram models now standardise the test set with **training** statistics (the original code used each set's own statistics; the paper describes training statistics).
- Development rows are shuffled with a fixed seed before `validation_split=0.15`, so the validation partition is random as described in the paper (Keras otherwise takes the last 15 % of rows).
- A fixed random seed is used throughout, so results can be repeated on the same machine.

---

## Citation
Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE, 13*(5), e0196391.
