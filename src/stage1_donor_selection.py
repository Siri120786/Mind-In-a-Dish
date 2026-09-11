"""
Stage 1: Donor / Cell-line Selection for Dravet Syndrome.

Computes similarity scores comparing candidate cellular models against the reference
Dravet syndrome disease signature (d90 untreated DS vs CTL log2FC).

No classifier or high-capacity ML is used. Similarity scores are cosine similarity
deviations rescaled to 0-100, and are NOT probabilities, clinical diagnoses, or
biological certainty.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

try:
    from src.gse256142_pipeline import (
        score_samples_to_signature,
        cosine_to_score_0_100,
        SCORE_CAPTION,
        SAMPLE_NAME_RE,
        CONTRAST_DAY,
        CONTRAST_TREATMENT,
    )
except ModuleNotFoundError:
    from gse256142_pipeline import (
        score_samples_to_signature,
        cosine_to_score_0_100,
        SCORE_CAPTION,
        SAMPLE_NAME_RE,
        CONTRAST_DAY,
        CONTRAST_TREATMENT,
    )


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def load_gse256142_scores(processed_dir: Path | str | None = None) -> pd.DataFrame:
    """Load precomputed GSE256142 Stage 1 similarity scores table."""
    data_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    path = data_dir / "gse256142_sample_similarity_scores.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Scores file not found: {path}. Run gse256142_pipeline.py first.")
    return pd.read_csv(path)


def load_gse256142_signature(processed_dir: Path | str | None = None) -> pd.DataFrame:
    """Load GSE256142 d90 untreated DS-vs-CTL disease signature table."""
    data_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    path = data_dir / "gse256142_disease_signature.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Signature file not found: {path}. Run gse256142_pipeline.py first.")
    return pd.read_csv(path)


def load_gse256142_normalized(processed_dir: Path | str | None = None) -> pd.DataFrame:
    """Load GSE256142 normalized log2(CPM+1) expression matrix (genes x samples)."""
    data_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    path = data_dir / "gse256142_normalized_log2cpm.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Normalized expression file not found: {path}. Run gse256142_pipeline.py first.")
    return pd.read_csv(path, index_col=0)


def load_gse256142_metadata(processed_dir: Path | str | None = None) -> pd.DataFrame:
    """Load GSE256142 sample metadata table."""
    data_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    path = data_dir / "gse256142_sample_metadata.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}. Run gse256142_pipeline.py first.")
    return pd.read_csv(path)


def extract_signature_series(
    disease_signature: pd.DataFrame | pd.Series | np.ndarray | list,
) -> pd.Series:
    """
    Extract a clean 1D Series of signed log2 fold-changes indexed by gene ID.
    Prevents wholesale flattening of multi-column signature DataFrames.
    """
    if isinstance(disease_signature, pd.DataFrame):
        id_col = None
        for col in ["ensembl_id", "Row.names", "gene_id"]:
            if col in disease_signature.columns:
                id_col = col
                break

        fc_col = None
        for col in ["log2fc_ds_minus_ctl", "log2fc", "log2_fc", "signature"]:
            if col in disease_signature.columns:
                fc_col = col
                break

        if id_col is not None and fc_col is not None:
            sig_df = disease_signature
            if "in_signature" in sig_df.columns and sig_df["in_signature"].dtype == bool:
                sig_df = sig_df.loc[sig_df["in_signature"]]
            return pd.Series(
                sig_df[fc_col].astype(float).values,
                index=sig_df[id_col].astype(str).values,
                name="log2fc_ds_minus_ctl",
            )
        elif disease_signature.shape[1] == 1:
            return disease_signature.iloc[:, 0].astype(float)
        else:
            raise ValueError(
                f"Multi-column signature DataFrame with columns {list(disease_signature.columns)} "
                "must contain an identifier column ('ensembl_id') and a fold-change column ('log2fc_ds_minus_ctl')."
            )
    elif isinstance(disease_signature, pd.Series):
        return disease_signature.astype(float)
    else:
        arr = np.asarray(disease_signature, dtype=float).flatten()
        return pd.Series(arr)


def detect_and_orient_matrix(
    expression_df: pd.DataFrame,
    signature_genes: set[str] | list[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Detect whether expression_df is (genes x samples) or (samples x genes),
    and return an oriented (samples x genes) DataFrame.
    Raises ValueError if orientation cannot be reliably determined.
    """
    if signature_genes is not None:
        sig_set = set(str(g) for g in signature_genes)
        index_matches = len(sig_set.intersection(str(x) for x in expression_df.index))
        col_matches = len(sig_set.intersection(str(x) for x in expression_df.columns))

        if index_matches > 0 and col_matches == 0:
            return expression_df.T, "genes_x_samples"
        elif col_matches > 0 and index_matches == 0:
            return expression_df, "samples_x_genes"
        elif index_matches > col_matches and col_matches < 5:
            return expression_df.T, "genes_x_samples"
        elif col_matches > index_matches and index_matches < 5:
            return expression_df, "samples_x_genes"

    # Structural heuristics
    has_sample_cols = any(
        isinstance(c, str) and (c.startswith("CTL_") or c.startswith("DS_"))
        for c in expression_df.columns
    )
    has_sample_index = any(
        isinstance(idx, str) and (idx.startswith("CTL_") or idx.startswith("DS_"))
        for idx in expression_df.index
    )
    has_gene_index = (
        expression_df.index.name in ["ensembl_id", "Row.names"]
        or any(str(x).startswith("ENSG") for x in expression_df.index[:10])
    )
    has_gene_cols = (
        any(str(c).startswith("ENSG") for c in expression_df.columns[:10])
        or any(str(c).startswith("gene_") for c in expression_df.columns)
    )

    if (has_sample_cols and has_gene_index) or (has_sample_cols and len(expression_df.index) > len(expression_df.columns)):
        return expression_df.T, "genes_x_samples"
    elif (has_sample_index and has_gene_cols) or ("cell_line_id" in expression_df.columns) or ("sample_id" in expression_df.columns):
        return expression_df, "samples_x_genes"
    else:
        raise ValueError(
            f"Cannot reliably determine expression matrix orientation: "
            f"shape={expression_df.shape}, index_sample={has_sample_index}, "
            f"col_sample={has_sample_cols}, index_gene={has_gene_index}, col_gene={has_gene_cols}."
        )


def score_gse256142_samples(
    expression_df: pd.DataFrame,
    disease_signature: pd.DataFrame | pd.Series | np.ndarray,
    metadata: pd.DataFrame | None = None,
    ctl_baseline: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Score GSE256142 samples against the d90 untreated DS vs CTL disease signature.

    - Handles both (genes x samples) and (samples x genes) matrix orientations.
    - Explicitly aligns genes using Ensembl IDs (e.g. 5,527 signature genes out of 44,487).
    - Extracts signed log2FC from multi-column signature DataFrames without wholesale flattening.
    - Computes similarity using expression deviation from d90 untreated CTL baseline.
    - Explicitly handles zero-norm deviation vectors.

    Parameters
    ----------
    expression_df: DataFrame containing normalized log2(CPM+1) expression data.
    disease_signature: Reference disease signature (DataFrame, Series, or 1D array).
    metadata: Optional metadata DataFrame with sample annotations.
    ctl_baseline: Optional reference control expression vector.

    Returns
    -------
    pd.DataFrame with ranked samples and similarity scores.
    """
    # 1. Extract 1D signature Series indexed by Ensembl ID
    sig_series = extract_signature_series(disease_signature)

    # 2. Detect and orient expression matrix to (samples x genes)
    samples_df, orientation = detect_and_orient_matrix(
        expression_df, signature_genes=sig_series.index
    )

    # 3. Extract sample IDs and isolate expression columns
    if "sample_id" in samples_df.columns:
        sample_ids = samples_df["sample_id"].astype(str).tolist()
        expr_only = samples_df.drop(columns=[c for c in ["sample_id", "cell_line_id", "tissue_origin", "genotype", "day", "treatment", "replicate"] if c in samples_df.columns])
    elif "cell_line_id" in samples_df.columns:
        sample_ids = samples_df["cell_line_id"].astype(str).tolist()
        expr_only = samples_df.drop(columns=[c for c in ["sample_id", "cell_line_id", "tissue_origin", "genotype", "day", "treatment", "replicate"] if c in samples_df.columns])
    else:
        sample_ids = [str(x) for x in samples_df.index]
        expr_only = samples_df

    # 4. Explicit Ensembl Gene Alignment (Fixes 44,487 vs 5,527 dimension mismatch)
    shared_genes = [g for g in sig_series.index if g in expr_only.columns]
    if not shared_genes:
        raise ValueError(
            f"No overlapping genes found between disease signature ({len(sig_series)} genes) "
            f"and expression matrix ({expr_only.shape[1]} genes)."
        )

    aligned_expr = expr_only[shared_genes].astype(float)
    aligned_sig = sig_series.loc[shared_genes].astype(float)

    # 5. Determine d90 CTL Baseline Expression Vector
    if ctl_baseline is not None:
        if isinstance(ctl_baseline, pd.Series):
            baseline_vec = ctl_baseline.reindex(shared_genes).astype(float).values
        else:
            baseline_vec = np.asarray(ctl_baseline, dtype=float).flatten()
            if len(baseline_vec) != len(shared_genes):
                raise ValueError(
                    f"ctl_baseline length ({len(baseline_vec)}) does not match shared genes ({len(shared_genes)})"
                )
    else:
        ctl_ids = []
        if metadata is not None and "sample_id" in metadata.columns:
            ctl_mask = (
                (metadata["genotype"] == "CTL")
                & (metadata["day"] == CONTRAST_DAY)
                & (metadata["treatment"] == CONTRAST_TREATMENT)
            )
            ctl_ids = metadata.loc[ctl_mask, "sample_id"].astype(str).tolist()
        else:
            for sid in sample_ids:
                m = SAMPLE_NAME_RE.match(sid)
                if m and m.group("genotype") == "CTL" and m.group("day") == CONTRAST_DAY and m.group("vpa") != "VPA":
                    ctl_ids.append(sid)

        matching_ctl_rows = [i for i, sid in enumerate(sample_ids) if sid in ctl_ids]
        if matching_ctl_rows:
            baseline_vec = aligned_expr.iloc[matching_ctl_rows].mean(axis=0).values
        else:
            # Fallback: check if precomputed baseline is available in signature table
            if isinstance(disease_signature, pd.DataFrame) and "mean_log2cpm_ctl" in disease_signature.columns and "ensembl_id" in disease_signature.columns:
                base_s = disease_signature.set_index("ensembl_id")["mean_log2cpm_ctl"]
                baseline_vec = base_s.reindex(shared_genes).astype(float).values
            else:
                try:
                    sig_table = load_gse256142_signature()
                    base_s = sig_table.set_index("ensembl_id")["mean_log2cpm_ctl"]
                    baseline_vec = base_s.reindex(shared_genes).astype(float).values
                except Exception:
                    baseline_vec = np.zeros(len(shared_genes), dtype=float)

    # 6. Calculate Expression Deviation from d90 CTL baseline
    deviation_matrix = aligned_expr.values - baseline_vec.reshape(1, -1)
    sig_vec = aligned_sig.values.reshape(1, -1)

    sig_norm = float(np.linalg.norm(sig_vec))
    if sig_norm <= 1e-12:
        raise ValueError("Disease signature vector has zero norm; cannot compute cosine similarity.")

    dev_norms = np.linalg.norm(deviation_matrix, axis=1)
    is_zero_deviation = dev_norms <= 1e-12

    # 7. Explicit Zero-Norm Deviation Handling (no silent 0/0 division)
    cosines = np.zeros(len(deviation_matrix), dtype=float)
    for i in range(len(deviation_matrix)):
        if is_zero_deviation[i]:
            # Exact match to baseline control: direction of deviation is undefined.
            # Explicitly assigned cosine 0.0 (neutral baseline similarity score 50.0).
            cosines[i] = 0.0
        else:
            cosines[i] = float(np.dot(deviation_matrix[i], sig_vec.flatten()) / (dev_norms[i] * sig_norm))

    scores = cosine_to_score_0_100(cosines)

    # 8. Build Results Table
    if metadata is not None and "sample_id" in metadata.columns:
        result = metadata.loc[metadata["sample_id"].astype(str).isin(sample_ids)].copy()
        result = result.set_index("sample_id").reindex(sample_ids).reset_index()
    else:
        meta_rows = []
        for sid in sample_ids:
            m = SAMPLE_NAME_RE.match(sid)
            if m:
                meta_rows.append({
                    "sample_id": sid,
                    "genotype": m.group("genotype"),
                    "day": m.group("day"),
                    "treatment": "VPA" if m.group("vpa") == "VPA" else "untreated",
                    "replicate": f"n_{m.group('replicate')}",
                })
            else:
                meta_rows.append({"sample_id": sid})
        result = pd.DataFrame(meta_rows)

    result["cosine_similarity"] = np.round(cosines, 4)
    result["similarity_score"] = scores
    result["is_zero_deviation"] = is_zero_deviation
    result["n_aligned_genes"] = len(shared_genes)
    # Backwards compatibility aliases for app.py
    result["cell_line_id"] = result["sample_id"]
    result["score"] = scores
    result["score_interpretation"] = SCORE_CAPTION

    return result.sort_values("similarity_score", ascending=False).reset_index(drop=True)


def score_donors(
    disease_signature: np.ndarray | pd.Series | pd.DataFrame,
    cell_line_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Score candidate cell lines or samples against a disease signature.
    Compatible with both real GSE256142 datasets and synthetic scaffold data.

    Parameters
    ----------
    disease_signature: 1D array, Series, or DataFrame representing the reference disease signature.
    cell_line_df: DataFrame containing candidate cell lines / samples.

    Returns
    -------
    pd.DataFrame with candidate ranking and similarity scores.
    """
    # Check if inputs are from the real GSE256142 dataset
    is_gse256142 = (
        isinstance(disease_signature, pd.DataFrame)
        and ("ensembl_id" in disease_signature.columns or "log2fc_ds_minus_ctl" in disease_signature.columns)
    ) or (
        isinstance(disease_signature, pd.Series)
        and any(str(idx).startswith("ENSG") for idx in disease_signature.index[:5])
    ) or (
        any(str(c).startswith("ENSG") for c in cell_line_df.columns[:10])
        or any(str(idx).startswith("ENSG") for idx in cell_line_df.index[:10])
    )

    if is_gse256142:
        return score_gse256142_samples(cell_line_df, disease_signature)

    # Legacy synthetic data path (cell_lines.csv with gene_1..gene_20)
    id_col = "cell_line_id" if "cell_line_id" in cell_line_df.columns else "sample_id"
    meta_cols = [c for c in ["tissue_origin", "genotype", "day", "treatment", "replicate"] if c in cell_line_df.columns]

    non_gene_cols = set([id_col] + meta_cols + ["score", "similarity_score", "cosine_similarity", "parse_ok", "is_zero_deviation"])
    gene_cols = [c for c in cell_line_df.columns if c not in non_gene_cols and c.startswith("gene_")]
    if not gene_cols:
        gene_cols = [c for c in cell_line_df.columns if c not in non_gene_cols]

    sig_series = extract_signature_series(disease_signature)
    sig_vec = sig_series.values.flatten()

    if len(gene_cols) != len(sig_vec):
        shared = [g for g in sig_series.index if g in gene_cols]
        if shared:
            gene_cols = shared
            sig_vec = sig_series.loc[shared].values.flatten()
        else:
            raise ValueError(
                f"Feature dimension mismatch: cell lines have {len(gene_cols)} features, "
                f"signature has {len(sig_vec)} features."
            )

    expression_matrix = cell_line_df[gene_cols].values
    similarities = cosine_similarity(expression_matrix, sig_vec.reshape(1, -1)).flatten()
    scores = cosine_to_score_0_100(similarities)

    result = cell_line_df[[id_col] + meta_cols].copy()
    result["similarity_score"] = scores
    result["cosine_similarity"] = np.round(similarities, 4)
    result["score"] = scores
    result["cell_line_id"] = result[id_col]
    result["score_interpretation"] = SCORE_CAPTION

    return result.sort_values("similarity_score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print("=== Mind in a Dish: Stage 1 Real GSE256142 Pipeline Verification ===")

    # Test 1: Load real processed GSE256142 datasets
    print("\n[Test 1] Loading processed GSE256142 datasets...")
    real_log2cpm = load_gse256142_normalized()
    real_signature = load_gse256142_signature()
    real_metadata = load_gse256142_metadata()
    print(f"  Normalized matrix shape (genes x samples): {real_log2cpm.shape}")
    print(f"  Disease signature shape (genes x columns): {real_signature.shape}")
    print(f"  Metadata shape (samples x columns): {real_metadata.shape}")

    # Test 2: Execute real scoring on (genes x samples) orientation with Ensembl alignment
    print("\n[Test 2] Scoring real GSE256142 data (genes x samples orientation)...")
    ranked_genes_by_samples = score_gse256142_samples(
        real_log2cpm, real_signature, real_metadata
    )
    print(f"  Successfully scored {len(ranked_genes_by_samples)} samples across {ranked_genes_by_samples['n_aligned_genes'].iloc[0]} aligned signature genes.")
    print("  Top 3 Candidates:")
    display_cols = ["sample_id", "genotype", "day", "treatment", "similarity_score", "cosine_similarity", "is_zero_deviation"]
    print(ranked_genes_by_samples[display_cols].head(3).to_string(index=False))

    # Test 3: Execute real scoring on (samples x genes) transposed orientation
    print("\n[Test 3] Scoring real GSE256142 data (transposed samples x genes orientation)...")
    ranked_transposed = score_gse256142_samples(
        real_log2cpm.T, real_signature, real_metadata
    )
    assert np.allclose(
        ranked_genes_by_samples["similarity_score"].values,
        ranked_transposed["similarity_score"].values,
    ), "Orientation invariance assertion failed!"
    print("  PASSED: Both orientations yield identical similarity scores.")

    # Test 4: Verify score_donors() adaptation on real inputs
    print("\n[Test 4] Testing score_donors() delegation with real GSE256142 inputs...")
    ranked_score_donors = score_donors(real_signature, real_log2cpm)
    assert np.allclose(
        ranked_genes_by_samples["similarity_score"].values,
        ranked_score_donors["similarity_score"].values,
    ), "score_donors() delegation assertion failed!"
    print("  PASSED: score_donors() seamlessly scores real GSE256142 inputs.")

    # Test 5: Explicit Zero-Norm Deviation Handling Test
    print("\n[Test 5] Testing explicit zero-norm deviation handling...")
    # Construct an exact CTL baseline sample (deviation = 0)
    ctl_mean = real_log2cpm[["CTL_iPSC_d90_n_1", "CTL_iPSC_d90_n_2"]].mean(axis=1)
    test_matrix = real_log2cpm.copy()
    test_matrix["EXACT_CTL_MATCH"] = ctl_mean
    ranked_with_zero = score_gse256142_samples(test_matrix, real_signature)
    exact_match_row = ranked_with_zero.loc[ranked_with_zero["sample_id"] == "EXACT_CTL_MATCH"].iloc[0]
    print(f"  Exact control match cosine: {exact_match_row['cosine_similarity']}")
    print(f"  Exact control match score: {exact_match_row['similarity_score']}")
    print(f"  is_zero_deviation flag: {exact_match_row['is_zero_deviation']}")
    assert exact_match_row["cosine_similarity"] == 0.0, "Zero-norm cosine should be explicitly 0.0"
    assert exact_match_row["similarity_score"] == 50.0, "Zero-norm similarity score should be 50.0"
    assert exact_match_row["is_zero_deviation"] == True, "is_zero_deviation flag should be True"
    print("  PASSED: Zero-norm deviation vector explicitly handled without undefined division.")

    # Test 6: Legacy Synthetic Data Backwards Compatibility Test (for app.py)
    print("\n[Test 6] Testing backwards compatibility with synthetic mock data (app.py)...")
    cell_lines = pd.read_csv(PROCESSED_DIR / "cell_lines.csv")
    synth_sig = pd.read_csv(PROCESSED_DIR / "disease_signature.csv", index_col=0).values.flatten()
    synth_ranked = score_donors(synth_sig, cell_lines)
    assert "cell_line_id" in synth_ranked.columns
    assert "score" in synth_ranked.columns
    print(f"  Top synthetic candidate: {synth_ranked.iloc[0]['cell_line_id']} (score: {synth_ranked.iloc[0]['score']})")
    print("  PASSED: Legacy synthetic scoring works without regression.")

    print("\n=== ALL STAGE 1 REPAIRS VERIFIED SUCCESSFULLY ===")


