"""
GSE256142 (counts file 1) processing for Stage 1.

Loads replicate-level raw HTSeq counts, parses sample metadata from column
names, normalizes to log2(CPM+1), builds a d90 untreated DS-vs-CTL log2-fold-
change signature, and scores every sample against that signature with cosine
similarity.

This module does not train a classifier. Similarity scores are not probabilities
and are not a diagnosis.

Primary input (do not substitute counts file 2 or GSE256068):
    data/raw/GSE256142_ImPheNet_counts_1_v2.csv.gz
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_COUNTS_PATH = PROJECT_DIR / "data" / "raw" / "GSE256142_ImPheNet_counts_1_v2.csv.gz"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

SAMPLE_NAME_RE = re.compile(
    r"^(?P<genotype>CTL|DS)_iPSC_(?P<day>d\d+)(?:_(?P<vpa>VPA))?_n_(?P<replicate>\d+)$"
)

# Pre-specified, non-learned filters for the signature gene set.
# log2FC is mean(log2(CPM+1))_DS - mean(log2(CPM+1))_CTL on the contrast samples.
MIN_MEAN_CPM_CONTRAST = 1.0
MIN_ABS_LOG2FC = 1.0

CONTRAST_DAY = "d90"
CONTRAST_TREATMENT = "untreated"
CONTRAST_GENOTYPES = ("CTL", "DS")

COUNTS_OUTPUT = "gse256142_sample_metadata.csv"
NORMALIZED_OUTPUT = "gse256142_normalized_log2cpm.csv"
SIGNATURE_OUTPUT = "gse256142_disease_signature.csv"
SCORES_OUTPUT = "gse256142_sample_similarity_scores.csv"

SCORE_CAPTION = (
    "Similarity score is cosine similarity between the sample's log2(CPM+1) "
    "deviation from the d90 untreated CTL mean and the DS-vs-CTL log2FC "
    "signature, rescaled from [-1, 1] to [0, 100]. It is not a probability "
    "or a diagnosis. Samples used to build the signature are scored for "
    "display only; those values are optimistic. Samples with exact zero deviation "
    "from the control baseline are explicitly assigned cosine 0.0 (similarity score 50.0)."
)


def load_gse256142_counts(path: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load GSE256142 file-1 counts and gene annotation.

    Parameters
    ----------
    path
        Gzipped semicolon-separated count table. Defaults to the repo raw file.

    Returns
    -------
    counts
        Integer count matrix, Ensembl gene IDs as index, samples as columns.
    gene_annotation
        Columns: ensembl_id, gene_name, gene_biotype. Duplicate gene symbols
        are kept as separate Ensembl rows and are never averaged.
    """
    path = Path(path) if path is not None else RAW_COUNTS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"GSE256142 counts file not found: {path}")

    raw = pd.read_csv(path, sep=";", compression="gzip")
    raw.columns = [str(c).rstrip(",") for c in raw.columns]

    if "Row.names" not in raw.columns:
        raise ValueError("Expected a 'Row.names' column with Ensembl gene IDs.")

    gene_name_col = "gtf_tags.gene_name"
    biotype_col = "gtf_tags.gene_biotype"
    sample_cols = [c for c in raw.columns if c not in ("Row.names", gene_name_col, biotype_col)]
    if not sample_cols:
        raise ValueError("No sample count columns found.")

    counts = raw.set_index("Row.names")[sample_cols].apply(pd.to_numeric, errors="coerce")
    if counts.isna().any().any():
        bad = int(counts.isna().sum().sum())
        raise ValueError(f"Non-numeric or missing count values: {bad}")
    if not np.allclose(counts.values, np.round(counts.values)):
        raise ValueError("Count matrix is not integer-like; refusing to treat as raw counts.")
    counts = counts.round().astype(np.int64)
    counts.index.name = "ensembl_id"

    names = raw.set_index("Row.names")[gene_name_col] if gene_name_col in raw.columns else None
    biotypes = raw.set_index("Row.names")[biotype_col] if biotype_col in raw.columns else None
    gene_annotation = pd.DataFrame({"ensembl_id": counts.index.astype(str)})
    gene_annotation["gene_name"] = (
        names.reindex(counts.index).astype(str).str.rstrip(",").replace({"nan": np.nan}).values
        if names is not None
        else np.nan
    )
    gene_annotation["gene_biotype"] = (
        biotypes.reindex(counts.index).astype(str).str.rstrip(",").replace({"nan": np.nan}).values
        if biotypes is not None
        else np.nan
    )
    gene_annotation["gene_name"] = gene_annotation["gene_name"].replace({"None": np.nan})
    gene_annotation["gene_biotype"] = gene_annotation["gene_biotype"].replace({"None": np.nan})
    return counts, gene_annotation.set_index("ensembl_id")


def parse_sample_metadata(sample_ids: list[str] | pd.Index) -> pd.DataFrame:
    """Parse genotype, day, treatment, and replicate from GSE256142 sample names.

    Expected pattern: ``{CTL|DS}_iPSC_{dXX}[_VPA]_n_{k}``.
    Treatment is 'VPA' if the token is present, otherwise 'untreated'.
    """
    rows = []
    unmatched = []
    for sample_id in sample_ids:
        match = SAMPLE_NAME_RE.match(str(sample_id))
        if match is None:
            unmatched.append(str(sample_id))
            rows.append(
                {
                    "sample_id": str(sample_id),
                    "genotype": np.nan,
                    "day": np.nan,
                    "treatment": np.nan,
                    "replicate": np.nan,
                    "model": "iPSC",
                    "parse_ok": False,
                }
            )
            continue
        rows.append(
            {
                "sample_id": str(sample_id),
                "genotype": match.group("genotype"),
                "day": match.group("day"),
                "treatment": "VPA" if match.group("vpa") == "VPA" else "untreated",
                "replicate": f"n_{match.group('replicate')}",
                "model": "iPSC",
                "parse_ok": True,
            }
        )
    metadata = pd.DataFrame(rows)
    if unmatched:
        raise ValueError(f"Unparseable sample column names: {unmatched}")
    return metadata


def filter_count_matrix(counts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop HTSeq/QC rows and genes that are zero in every sample.

    Ensembl IDs remain the index. Duplicate gene *symbols* are not merged.
    """
    n_input_genes, n_samples = counts.shape
    qc_mask = counts.index.astype(str).str.startswith("__")
    n_qc = int(qc_mask.sum())
    filtered = counts.loc[~qc_mask]
    nonzero_mask = filtered.sum(axis=1) > 0
    n_all_zero = int((~nonzero_mask).sum())
    filtered = filtered.loc[nonzero_mask]
    summary = {
        "n_input_genes": n_input_genes,
        "n_samples": n_samples,
        "n_htseq_qc_rows_removed": n_qc,
        "n_all_zero_genes_removed": n_all_zero,
        "n_genes_retained": int(filtered.shape[0]),
    }
    return filtered, summary


def compute_log2_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """Library-size normalize to CPM, then log2(CPM + 1).

    This matrix is for exploratory PCA/similarity only. It is not raw counts
    and should not be passed to count-based DE tools as if it were.
    """
    library_size = counts.sum(axis=0)
    if (library_size <= 0).any():
        raise ValueError(f"Non-positive library sizes: {library_size.to_dict()}")
    cpm = counts.div(library_size, axis=1) * 1e6
    log2cpm = np.log2(cpm + 1.0)
    log2cpm.index.name = "ensembl_id"
    return log2cpm


def _contrast_sample_ids(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    ctl = metadata.loc[
        (metadata["genotype"] == "CTL")
        & (metadata["day"] == CONTRAST_DAY)
        & (metadata["treatment"] == CONTRAST_TREATMENT),
        "sample_id",
    ].tolist()
    ds = metadata.loc[
        (metadata["genotype"] == "DS")
        & (metadata["day"] == CONTRAST_DAY)
        & (metadata["treatment"] == CONTRAST_TREATMENT),
        "sample_id",
    ].tolist()
    return ctl, ds


def build_d90_untreated_ds_vs_ctl_signature(
    log2cpm: pd.DataFrame,
    metadata: pd.DataFrame,
    gene_annotation: pd.DataFrame,
    min_mean_cpm: float = MIN_MEAN_CPM_CONTRAST,
    min_abs_log2fc: float = MIN_ABS_LOG2FC,
) -> tuple[pd.DataFrame, dict]:
    """Build a named Ensembl log2FC vector: d90 untreated DS minus CTL.

    Sample sizes are taken from metadata and returned in ``contrast_info``.
    No p-values or trained models are used; with n=2 vs n=2, |log2FC| is a
    descriptive filter only, not inferential differential expression.
    """
    ctl_ids, ds_ids = _contrast_sample_ids(metadata)
    n_ctl, n_ds = len(ctl_ids), len(ds_ids)
    if n_ctl < 1 or n_ds < 1:
        raise ValueError(
            f"Contrast requires CTL and DS samples at {CONTRAST_DAY} "
            f"{CONTRAST_TREATMENT}; got n_ctl={n_ctl}, n_ds={n_ds}."
        )

    missing = [s for s in ctl_ids + ds_ids if s not in log2cpm.columns]
    if missing:
        raise ValueError(f"Contrast samples missing from expression matrix: {missing}")

    ctl_mat = log2cpm[ctl_ids]
    ds_mat = log2cpm[ds_ids]
    mean_ctl = ctl_mat.mean(axis=1)
    mean_ds = ds_mat.mean(axis=1)
    log2fc = mean_ds - mean_ctl

    # Mean CPM on the original count scale is recovered from log2(CPM+1)
    # as 2^x - 1. Filter on the average of those reconstructed CPMs.
    mean_cpm_contrast = (
        np.maximum(np.power(2.0, ctl_mat) - 1.0, 0.0).mean(axis=1)
        + np.maximum(np.power(2.0, ds_mat) - 1.0, 0.0).mean(axis=1)
    ) / 2.0

    keep = (mean_cpm_contrast >= min_mean_cpm) & (log2fc.abs() >= min_abs_log2fc)
    signature = pd.DataFrame(
        {
            "ensembl_id": log2cpm.index.astype(str),
            "gene_name": gene_annotation.reindex(log2cpm.index)["gene_name"].values,
            "gene_biotype": gene_annotation.reindex(log2cpm.index)["gene_biotype"].values,
            "log2fc_ds_minus_ctl": log2fc.values,
            "mean_log2cpm_ctl": mean_ctl.values,
            "mean_log2cpm_ds": mean_ds.values,
            "mean_cpm_contrast": mean_cpm_contrast.values,
            "in_signature": keep.values,
        }
    )
    signature_genes = signature.loc[signature["in_signature"]].copy()
    contrast_info = {
        "contrast": f"{CONTRAST_DAY} untreated DS vs CTL",
        "n_ctl": n_ctl,
        "n_ds": n_ds,
        "ctl_sample_ids": ctl_ids,
        "ds_sample_ids": ds_ids,
        "min_mean_cpm": min_mean_cpm,
        "min_abs_log2fc": min_abs_log2fc,
        "n_genes_tested": int(log2cpm.shape[0]),
        "n_signature_genes": int(keep.sum()),
        "log2fc_definition": "mean(log2(CPM+1))_DS - mean(log2(CPM+1))_CTL",
        "note": (
            f"Descriptive log2FC filter only (n_ctl={n_ctl}, n_ds={n_ds}). "
            "Not DESeq2 and not a statistical claim of differential expression."
        ),
    }
    if signature_genes.empty:
        raise ValueError(
            "No genes passed the signature filters "
            f"(min_mean_cpm={min_mean_cpm}, min_abs_log2fc={min_abs_log2fc})."
        )
    return signature_genes.reset_index(drop=True), contrast_info


def cosine_to_score_0_100(cosine_values: np.ndarray) -> np.ndarray:
    """Rescale cosine similarity from [-1, 1] to [0, 100] for display."""
    return np.round((np.asarray(cosine_values, dtype=float) + 1.0) / 2.0 * 100.0, 1)


def score_samples_to_signature(
    log2cpm: pd.DataFrame,
    metadata: pd.DataFrame,
    signature: pd.DataFrame,
) -> pd.DataFrame:
    """Score each sample against the DS-vs-CTL log2FC signature.

    For each sample, the feature vector is log2(CPM+1) minus the mean
    log2(CPM+1) of d90 untreated CTL samples, restricted to signature genes.
    Cosine similarity is computed against the signature log2FC vector.

    Returns a table with cosine in [-1, 1] and a 0-100 display score.
    """
    ctl_ids, ds_ids = _contrast_sample_ids(metadata)
    genes = signature["ensembl_id"].astype(str).tolist()
    missing_genes = [g for g in genes if g not in log2cpm.index]
    if missing_genes:
        raise ValueError(f"{len(missing_genes)} signature genes missing from log2cpm.")

    sample_mat = log2cpm.loc[genes]
    ctl_mean = sample_mat[ctl_ids].mean(axis=1)
    deviation = sample_mat.sub(ctl_mean, axis=0)
    log2fc = signature.set_index("ensembl_id").loc[genes, "log2fc_ds_minus_ctl"].astype(float)

    dev_mat = deviation.T.values
    sig_mat = log2fc.values.reshape(1, -1)
    sig_norm = float(np.linalg.norm(sig_mat))
    if sig_norm <= 1e-12:
        raise ValueError("Disease signature vector has zero norm.")

    dev_norms = np.linalg.norm(dev_mat, axis=1)
    zero_norm_mask = dev_norms <= 1e-12

    cosines = np.zeros(len(dev_mat), dtype=float)
    if not np.all(zero_norm_mask):
        cosines[~zero_norm_mask] = (
            dev_mat[~zero_norm_mask] @ sig_mat.T
        ).flatten() / (dev_norms[~zero_norm_mask] * sig_norm)
    # Exact control baseline match: cosine is explicitly 0.0 (neutral score 50.0)
    cosines[zero_norm_mask] = 0.0
    scores = cosine_to_score_0_100(cosines)

    used_in_contrast = set(ctl_ids + ds_ids)
    result = metadata.copy()
    result["cosine_similarity"] = np.round(cosines, 4)
    result["similarity_score"] = scores
    result["is_zero_deviation"] = zero_norm_mask
    result["used_in_signature_contrast"] = result["sample_id"].isin(used_in_contrast)
    result["n_signature_genes"] = len(genes)
    result["n_ctl_contrast"] = len(ctl_ids)
    result["n_ds_contrast"] = len(ds_ids)
    result["score_interpretation"] = SCORE_CAPTION
    result = result.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    return result


def save_pipeline_tables(
    metadata: pd.DataFrame,
    log2cpm: pd.DataFrame,
    signature: pd.DataFrame,
    scores: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Write metadata, log2(CPM+1), signature, and scores to data/processed/."""
    output_dir = Path(output_dir) if output_dir is not None else PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metadata": output_dir / COUNTS_OUTPUT,
        "normalized": output_dir / NORMALIZED_OUTPUT,
        "signature": output_dir / SIGNATURE_OUTPUT,
        "scores": output_dir / SCORES_OUTPUT,
    }
    metadata.to_csv(paths["metadata"], index=False)
    log2cpm.to_csv(paths["normalized"], index=True)
    signature.to_csv(paths["signature"], index=False)
    scores.to_csv(paths["scores"], index=False)
    return paths


def run_gse256142_stage1_pipeline(
    counts_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict:
    """Run the full Stage 1 GSE256142 file-1 pipeline and write processed tables.

    Returns a dictionary with shapes, contrast sample sizes, output paths, and
    any warnings. Does not modify the raw gzip file.
    """
    warnings: list[str] = []
    counts, gene_annotation = load_gse256142_counts(counts_path)
    input_shape = tuple(counts.shape)

    n_dup_symbols = int(
        gene_annotation["gene_name"].dropna().duplicated().sum()
    )
    if n_dup_symbols:
        warnings.append(
            f"{n_dup_symbols} extra rows share a gene symbol with another Ensembl ID; "
            "rows were kept separate and not merged."
        )

    metadata = parse_sample_metadata(counts.columns)
    counts, filter_summary = filter_count_matrix(counts)
    metadata = metadata.loc[metadata["sample_id"].isin(counts.columns)].reset_index(drop=True)

    n_symbol_na = int(gene_annotation.reindex(counts.index)["gene_name"].isna().sum())
    if n_symbol_na:
        warnings.append(
            f"{n_symbol_na} retained genes have no gene symbol; Ensembl IDs are used."
        )

    log2cpm = compute_log2_cpm(counts)
    signature, contrast_info = build_d90_untreated_ds_vs_ctl_signature(
        log2cpm, metadata, gene_annotation
    )
    if contrast_info["n_ctl"] < 3 or contrast_info["n_ds"] < 3:
        warnings.append(
            f"Signature contrast sample size is small "
            f"(n_ctl={contrast_info['n_ctl']}, n_ds={contrast_info['n_ds']}). "
            "|log2FC| filters are descriptive only."
        )

    scores = score_samples_to_signature(log2cpm, metadata, signature)
    paths = save_pipeline_tables(metadata, log2cpm, signature, scores, output_dir)

    return {
        "status": "success",
        "input_counts_path": str(Path(counts_path) if counts_path is not None else RAW_COUNTS_PATH),
        "input_shape_genes_by_samples": input_shape,
        "normalized_shape_genes_by_samples": tuple(log2cpm.shape),
        "n_genes_retained": int(log2cpm.shape[0]),
        "n_genes_in_disease_signature": int(signature.shape[0]),
        "filter_summary": filter_summary,
        "contrast_info": contrast_info,
        "metadata_summary": {
            "n_samples": int(metadata.shape[0]),
            "genotype_counts": metadata["genotype"].value_counts().to_dict(),
            "day_counts": metadata["day"].value_counts().to_dict(),
            "treatment_counts": metadata["treatment"].value_counts().to_dict(),
        },
        "output_paths": {k: str(v) for k, v in paths.items()},
        "warnings": warnings,
        "score_interpretation": SCORE_CAPTION,
    }


if __name__ == "__main__":
    result = run_gse256142_stage1_pipeline()
    print("status:", result["status"])
    print("input_shape (genes x samples):", result["input_shape_genes_by_samples"])
    print("normalized_shape (genes x samples):", result["normalized_shape_genes_by_samples"])
    print("n_genes_retained:", result["n_genes_retained"])
    print("n_signature_genes:", result["n_genes_in_disease_signature"])
    print("filter_summary:", result["filter_summary"])
    print("contrast_info n_ctl/n_ds:", result["contrast_info"]["n_ctl"], result["contrast_info"]["n_ds"])
    print("contrast samples CTL:", result["contrast_info"]["ctl_sample_ids"])
    print("contrast samples DS:", result["contrast_info"]["ds_sample_ids"])
    print("metadata_summary:", result["metadata_summary"])
    print("outputs:", result["output_paths"])
    print("warnings:")
    for w in result["warnings"]:
        print(" -", w)
    if result["warnings"] == []:
        print(" - none")
