"""
Shared helpers used across all four stages.
Fill these in as you build each stage — start simple, expand only if needed.
"""

import pickle
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def save_model(model, name: str):
    """Save a trained model to models/<name>.pkl"""
    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)


def load_model(name: str):
    """Load a trained model from models/<name>.pkl"""
    with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)
