"""
Stage 1: Donor / Cell-line Selection

No training needed here — this is a similarity scoring function.

TODO (when we build this stage):
1. Load candidate cell-line expression profiles from data/processed/cell_lines.csv
2. Load the target disease's reference expression signature
3. Score each candidate with cosine similarity against the signature
4. Return a ranked DataFrame: cell_line_id, tissue_origin, score
"""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd


def score_donors(disease_signature: np.ndarray, cell_line_df: pd.DataFrame) -> pd.DataFrame:
    """
    disease_signature: 1D array, the reference expression signature for the disease
    cell_line_df: DataFrame with a 'cell_line_id', 'tissue_origin', and expression columns

    Returns cell_line_df with an added 'score' column, sorted descending.
    """
    # TODO: implement cosine similarity scoring
    raise NotImplementedError("Fill this in during Stage 1 build session")
