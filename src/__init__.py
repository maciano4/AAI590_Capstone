"""Helper package for the RAVDESS speech emotion recognition capstone (AAI 590).

Modules
-------
config      : project paths, audio/feature constants, random-seed helper
data        : dataset acquisition, filename parsing, cleaning, speaker-independent splits
features    : MFCC / log-Mel / expanded acoustic feature extraction and caching
models      : Keras builders for the MLP, CNN and Transformer (+ SpecAugment layer)
evaluation  : metrics, confusion-matrix and training-curve plotting helpers
"""
