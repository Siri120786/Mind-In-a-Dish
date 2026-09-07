"""
Stage 2: AI Phenotyping

This IS a real trained model — a small RandomForest classifier.

TODO (when we build this stage):
1. Load reference trace data (Allen Institute / OpenNeuro) from data/processed/
2. Extract features per trace: firing rate, spike count, waveform stats
3. Train a RandomForestClassifier on labeled disease-like vs healthy-like traces
4. Save the trained model with utils.save_model()
5. Write a predict_trace() function that classifies a new trace and
   returns (label, confidence, abnormal_segment_indices)
"""

from sklearn.ensemble import RandomForestClassifier
import numpy as np


def extract_features(trace: np.ndarray) -> dict:
    """Extract simple features from a 1D neural activity trace."""
    # TODO: firing rate, spike count, waveform variance, etc.
    raise NotImplementedError("Fill this in during Stage 2 build session")


def train_classifier(X, y):
    """Train and return a RandomForestClassifier."""
    # TODO: fit RandomForestClassifier(n_estimators=100, random_state=42)
    raise NotImplementedError("Fill this in during Stage 2 build session")


def predict_trace(model, trace: np.ndarray):
    """Classify a trace, return label, confidence, and flagged abnormal region."""
    # TODO: predict + locate the abnormal segment (e.g. sliding window with highest anomaly score)
    raise NotImplementedError("Fill this in during Stage 2 build session")
