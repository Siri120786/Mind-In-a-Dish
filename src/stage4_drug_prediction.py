"""
Stage 4: Drug Response Prediction

This IS a real trained model — a small regression/XGBoost model.

TODO (when we build this stage):
1. Load a GDSC slice from data/processed/ (drug + cell-line + sensitivity/IC50)
2. Train a regression model (start with sklearn's GradientBoostingRegressor,
   or XGBoost if installed cleanly) to predict sensitivity from drug + cell-line features
3. Save the trained model with utils.save_model()
4. Write rank_drugs() that scores every candidate drug and returns a sorted leaderboard
"""

import pandas as pd


def train_predictor(X, y):
    """Train and return a regression model predicting drug sensitivity."""
    # TODO: fit GradientBoostingRegressor or XGBRegressor
    raise NotImplementedError("Fill this in during Stage 4 build session")


def rank_drugs(model, candidate_drugs_df: pd.DataFrame) -> pd.DataFrame:
    """Score every candidate drug, return sorted leaderboard: drug_id, predicted_score, rank."""
    # TODO: predict + sort descending + assign rank
    raise NotImplementedError("Fill this in during Stage 4 build session")
