"""
Stage 1: Donor / Cell-line Selection

No training needed here -- this is a similarity scoring function.

To swap in real data later: replace data/processed/cell_lines.csv and
data/processed/disease_signature.csv with real DepMap/Human Cell Atlas exports
in the same column shape. Nothing in this file needs to change.
"""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd


def score_donors(disease_signature: np.ndarray, cell_line_df: pd.DataFrame) -> pd.DataFrame:
    """
    disease_signature: 1D array, the reference expression signature for the disease
    cell_line_df: DataFrame with 'cell_line_id', 'tissue_origin', and gene_* columns

    Returns cell_line_df with an added 'score' column (0-100), sorted descending.
    """
    gene_cols = [c for c in cell_line_df.columns if c.startswith("gene_")]
    expression_matrix = cell_line_df[gene_cols].values

    similarities = cosine_similarity(expression_matrix, disease_signature.reshape(1, -1)).flatten()

    # Rescale cosine similarity (-1 to 1) into an easier-to-read 0-100 score
    scores = ((similarities + 1) / 2 * 100).round(1)

    result = cell_line_df[["cell_line_id", "tissue_origin"]].copy()
    result["score"] = scores
    return result.sort_values("score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    # Quick manual test: python src/stage1_donor_selection.py
    from pathlib import Path

    data_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    cell_lines = pd.read_csv(data_dir / "cell_lines.csv")
    signature = pd.read_csv(data_dir / "disease_signature.csv", index_col=0).values.flatten()

    ranked = score_donors(signature, cell_lines)
    print(ranked)
    print(f"\nTop pick: {ranked.iloc[0]['cell_line_id']} (score: {ranked.iloc[0]['score']})")
