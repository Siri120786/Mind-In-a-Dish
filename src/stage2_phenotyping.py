"""
Stage 2: Real-Data Transcriptomic Phenotyping for Dravet Syndrome.
=================================================================

Performs transparent, sample-level transcriptomic phenotyping and exploratory PCA
on cellular models using the real processed GSE256142 dataset.

SCIENTIFIC & METHODOLOGICAL PRINCIPLES:
1. Exploratory PCA & Selection Dependency:
   - PCA is performed on the 14 samples across the 5,527 disease signature genes.
   - This is strictly an exploratory, descriptive visualization, NOT an independent validation,
     clinical classification, or proof of disease phenotype.
   - Because the 5,527-gene feature set was derived from the d90 untreated DS (n=2) vs CTL (n=2)
     contrast, sample separation along PC axes is intrinsically expected and subject to selection
     circularity. This dependency is explicitly documented.
2. Explained Variance Reporting:
   - PC1, PC2, and PC3 explained variance ratios are reported empirically. No arbitrary automated
     thresholds on biological variance are imposed.
   - Interpretations are descriptive, based on experimental metadata (day, genotype, treatment).
3. Descriptive Centroid Distances:
   - Distances to the d90 untreated CTL and DS centroids in PCA space are strictly descriptive
     Euclidean distances.
   - They are never converted into probabilities, disease severity scores, diagnoses, or clinical predictions.
4. Metric Independence:
   - Stage 1 cosine similarity scores are displayed alongside PCA coordinates for side-by-side
     comparison, but no composite AI score, weighted score, or probability is generated.
5. Cohort Limitations:
   - Total cohort size is n=14 samples, with key contrast groups having n=2 biological replicates.
6. No High-Capacity ML:
   - No Random Forest, XGBoost, SVMs, neural networks, or deep learning classifiers.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Processed input file paths (Stage 1 outputs - LOCKED)
NORMALIZED_MATRIX_PATH = PROCESSED_DIR / "gse256142_normalized_log2cpm.csv"
SAMPLE_METADATA_PATH = PROCESSED_DIR / "gse256142_sample_metadata.csv"
DISEASE_SIGNATURE_PATH = PROCESSED_DIR / "gse256142_disease_signature.csv"
SIMILARITY_SCORES_PATH = PROCESSED_DIR / "gse256142_sample_similarity_scores.csv"

# Stage 2 output file paths
STAGE2_PCA_PATH = PROCESSED_DIR / "gse256142_stage2_pca.csv"
STAGE2_MARKER_PANEL_PATH = PROCESSED_DIR / "gse256142_marker_panel.csv"
STAGE2_PHENOTYPE_SUMMARY_PATH = PROCESSED_DIR / "gse256142_phenotype_summary.csv"

PCA_SELECTION_NOTE = (
    "Exploratory PCA on 5,527 disease-signature genes. Note: Feature space was derived from the "
    "d90 untreated DS (n=2) vs CTL (n=2) contrast, so sample separation along PC axes reflects "
    "selection-informed variance rather than independent validation."
)

DATA_NOTES = (
    "Descriptive exploratory metrics across GSE256142 cohort (n=14 samples total; contrast groups n=2). "
    "Euclidean distances and Stage 1 cosine similarity scores are independent descriptive metrics, "
    "not clinical probabilities, diagnoses, or validated disease severity scores."
)

# Canonical neurodevelopmental, interneuron, and ion channel marker panel
VERIFIED_MARKERS = [
    {"ensembl_id": "ENSG00000144285", "gene_name": "SCN1A", "canonical_role": "Primary Dravet Nav1.1 alpha-subunit"},
    {"ensembl_id": "ENSG00000105711", "gene_name": "SCN1B", "canonical_role": "Sodium channel beta-1 subunit"},
    {"ensembl_id": "ENSG00000136531", "gene_name": "SCN2A", "canonical_role": "Sodium channel Nav1.2 alpha-subunit"},
    {"ensembl_id": "ENSG00000196876", "gene_name": "SCN8A", "canonical_role": "Sodium channel Nav1.6 alpha-subunit"},
    {"ensembl_id": "ENSG00000128683", "gene_name": "GAD1", "canonical_role": "GABA synthetic enzyme GAD67"},
    {"ensembl_id": "ENSG00000136750", "gene_name": "GAD2", "canonical_role": "GABA synthetic enzyme GAD65"},
    {"ensembl_id": "ENSG00000101438", "gene_name": "SLC32A1", "canonical_role": "Vesicular GABA transporter (VGAT)"},
    {"ensembl_id": "ENSG00000104888", "gene_name": "SLC17A7", "canonical_role": "Vesicular glutamate transporter 1 (VGLUT1)"},
    {"ensembl_id": "ENSG00000091664", "gene_name": "SLC17A6", "canonical_role": "Vesicular glutamate transporter 2 (VGLUT2)"},
    {"ensembl_id": "ENSG00000100362", "gene_name": "PVALB", "canonical_role": "Parvalbumin interneuron marker"},
    {"ensembl_id": "ENSG00000157005", "gene_name": "SST", "canonical_role": "Somatostatin interneuron marker"},
    {"ensembl_id": "ENSG00000146469", "gene_name": "VIP", "canonical_role": "VIP interneuron marker"},
    {"ensembl_id": "ENSG00000104327", "gene_name": "CALB1", "canonical_role": "Calbindin 1 interneuron marker"},
    {"ensembl_id": "ENSG00000172137", "gene_name": "CALB2", "canonical_role": "Calretinin interneuron marker"},
    {"ensembl_id": "ENSG00000167281", "gene_name": "RBFOX3", "canonical_role": "Mature neuronal marker (NeuN)"},
    {"ensembl_id": "ENSG00000078018", "gene_name": "MAP2", "canonical_role": "Dendritic neuronal marker"},
    {"ensembl_id": "ENSG00000258947", "gene_name": "TUBB3", "canonical_role": "Pan-neuronal beta-III-tubulin"},
    {"ensembl_id": "ENSG00000131095", "gene_name": "GFAP", "canonical_role": "Astrocyte / glial marker"},
]


def load_stage2_data(processed_dir: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the locked Stage 1 processed files required for Stage 2 phenotyping.

    Returns
    -------
    (df_norm, df_meta, df_sig, df_scores)
    """
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR

    norm_path = base_dir / "gse256142_normalized_log2cpm.csv"
    meta_path = base_dir / "gse256142_sample_metadata.csv"
    sig_path = base_dir / "gse256142_disease_signature.csv"
    scores_path = base_dir / "gse256142_sample_similarity_scores.csv"

    for p in (norm_path, meta_path, sig_path, scores_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required Stage 1 processed file not found: {p}")

    df_norm = pd.read_csv(norm_path).set_index("ensembl_id")
    df_meta = pd.read_csv(meta_path)
    df_sig = pd.read_csv(sig_path)
    df_scores = pd.read_csv(scores_path)

    return df_norm, df_meta, df_sig, df_scores


def compute_transcriptomic_pca(
    df_norm: pd.DataFrame,
    df_meta: pd.DataFrame,
    df_sig: pd.DataFrame,
    n_components: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """Perform exploratory Principal Component Analysis across the disease-signature feature space.

    Parameters
    ----------
    df_norm : pd.DataFrame
        Normalized log2(CPM+1) expression matrix (genes x samples).
    df_meta : pd.DataFrame
        Sample metadata with 'sample_id', 'genotype', 'day', 'treatment', 'replicate'.
    df_sig : pd.DataFrame
        Disease signature containing 'ensembl_id'.
    n_components : int
        Number of principal components to extract (default: 3).

    Returns
    -------
    (df_pca, pca_summary)
        df_pca: DataFrame with sample metadata, PC coordinates, and explained variance.
        pca_summary: Dictionary containing explained variance ratios and methodology notes.
    """
    sample_cols = df_meta["sample_id"].tolist()
    missing_samples = [s for s in sample_cols if s not in df_norm.columns]
    if missing_samples:
        raise ValueError(f"Metadata samples missing from normalized matrix: {missing_samples}")

    # Align signature genes with normalized matrix
    sig_ensembl = df_sig["ensembl_id"].dropna().unique()
    common_genes = [g for g in sig_ensembl if g in df_norm.index]
    if len(common_genes) == 0:
        raise ValueError("No overlapping signature genes found in normalized expression matrix.")

    # Matrix: samples as rows, signature genes as columns (14 x 5527)
    X = df_norm.loc[common_genes, sample_cols].T.values

    # Standardize features (mean-center and unit variance per gene across samples)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    var_ratios = pca.explained_variance_ratio_

    df_pca = df_meta.copy()
    for i in range(n_components):
        df_pca[f"PC{i+1}"] = np.round(X_pca[:, i], 4)
        df_pca[f"explained_variance_PC{i+1}"] = np.round(var_ratios[i], 4)

    df_pca["feature_space"] = "GSE256142_disease_signature"
    df_pca["n_signature_genes_used"] = len(common_genes)
    df_pca["pca_notes"] = PCA_SELECTION_NOTE

    pca_summary = {
        "n_samples": len(sample_cols),
        "n_features_used": len(common_genes),
        "explained_variance_ratios": [float(np.round(r, 4)) for r in var_ratios],
        "cumulative_explained_variance": float(np.round(np.sum(var_ratios), 4)),
        "selection_dependency_documented": True,
    }

    return df_pca, pca_summary


def compute_centroid_distances(df_pca: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive Euclidean distances in PCA space to d90 untreated centroids.

    Centroids are computed from:
    - CTL d90 untreated: average of PC1, PC2, PC3 for CTL d90 untreated samples (n=2).
    - DS d90 untreated: average of PC1, PC2, PC3 for DS d90 untreated samples (n=2).

    Parameters
    ----------
    df_pca : pd.DataFrame
        DataFrame containing sample metadata and 'PC1', 'PC2', 'PC3'.

    Returns
    -------
    pd.DataFrame with added columns:
        - euclidean_dist_to_ctl_d90_centroid
        - euclidean_dist_to_ds_d90_centroid
    """
    df = df_pca.copy()

    ctl_d90_mask = (df["genotype"] == "CTL") & (df["day"] == "d90") & (df["treatment"] == "untreated")
    ds_d90_mask = (df["genotype"] == "DS") & (df["day"] == "d90") & (df["treatment"] == "untreated")

    if ctl_d90_mask.sum() == 0 or ds_d90_mask.sum() == 0:
        raise ValueError("Cannot calculate reference centroids: missing d90 untreated CTL or DS samples.")

    ctl_centroid = df.loc[ctl_d90_mask, ["PC1", "PC2", "PC3"]].mean().values
    ds_centroid = df.loc[ds_d90_mask, ["PC1", "PC2", "PC3"]].mean().values

    coords = df[["PC1", "PC2", "PC3"]].values
    dist_ctl = np.sqrt(np.sum((coords - ctl_centroid) ** 2, axis=1))
    dist_ds = np.sqrt(np.sum((coords - ds_centroid) ** 2, axis=1))

    df["euclidean_dist_to_ctl_d90_centroid"] = np.round(dist_ctl, 4)
    df["euclidean_dist_to_ds_d90_centroid"] = np.round(dist_ds, 4)

    return df


def extract_marker_gene_panel(
    df_norm: pd.DataFrame,
    df_meta: pd.DataFrame,
    df_sig: pd.DataFrame,
    marker_list: list[dict] | None = None,
) -> pd.DataFrame:
    """Extract expression profiles and condition-level means for canonical marker genes.

    Parameters
    ----------
    df_norm : pd.DataFrame
        Normalized log2(CPM+1) expression matrix (genes x samples).
    df_meta : pd.DataFrame
        Sample metadata with 'sample_id', 'genotype', 'day', 'treatment'.
    df_sig : pd.DataFrame
        Disease signature containing 'ensembl_id' and 'log2fc_ds_minus_ctl'.
    marker_list : list of dict, optional
        List of dicts with 'ensembl_id', 'gene_name', 'canonical_role'.

    Returns
    -------
    pd.DataFrame with marker rows, individual sample log2(CPM+1) values, and condition means.
    """
    markers = marker_list if marker_list is not None else VERIFIED_MARKERS
    sample_cols = df_meta["sample_id"].tolist()

    # Precompute signature log2FC map
    sig_log2fc_map = {}
    if "log2fc_ds_minus_ctl" in df_sig.columns and "ensembl_id" in df_sig.columns:
        sig_log2fc_map = df_sig.set_index("ensembl_id")["log2fc_ds_minus_ctl"].to_dict()

    # Define biological condition groups
    groups = {
        "mean_CTL_d21_untreated": df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d21") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist(),
        "mean_CTL_d35_untreated": df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d35") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist(),
        "mean_CTL_d90_untreated": df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist(),
        "mean_CTL_d90_VPA": df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "VPA")]["sample_id"].tolist(),
        "mean_DS_d35_untreated": df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d35") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist(),
        "mean_DS_d90_untreated": df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist(),
        "mean_DS_d90_VPA": df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "VPA")]["sample_id"].tolist(),
    }

    rows = []
    for m in markers:
        ens_id = m["ensembl_id"]
        gene_name = m["gene_name"]
        role = m["canonical_role"]

        if ens_id in df_norm.index:
            expr_series = df_norm.loc[ens_id, sample_cols]
            row_dict = {
                "ensembl_id": ens_id,
                "gene_name": gene_name,
                "canonical_role": role,
                "present_in_matrix": True,
                "in_5527_disease_signature": ens_id in sig_log2fc_map,
                "d90_sig_log2fc": round(sig_log2fc_map[ens_id], 4) if ens_id in sig_log2fc_map else np.nan,
            }
            # Individual sample values
            for s in sample_cols:
                row_dict[s] = round(float(expr_series[s]), 4)

            # Condition group means
            for grp_name, grp_samples in groups.items():
                row_dict[grp_name] = round(float(expr_series[grp_samples].mean()), 4) if grp_samples else np.nan

        else:
            # Explicitly report absent marker rather than inventing identifiers
            row_dict = {
                "ensembl_id": ens_id,
                "gene_name": gene_name,
                "canonical_role": role,
                "present_in_matrix": False,
                "in_5527_disease_signature": False,
                "d90_sig_log2fc": np.nan,
            }
            for s in sample_cols:
                row_dict[s] = np.nan
            for grp_name in groups.keys():
                row_dict[grp_name] = np.nan

        rows.append(row_dict)

    return pd.DataFrame(rows)


def generate_phenotype_summary(
    df_pca_distances: pd.DataFrame,
    df_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Consolidate sample metadata, PCA coordinates, centroid distances, and Stage 1 scores.

    Keeps metrics independently interpretable without computing a combined or composite score.

    Parameters
    ----------
    df_pca_distances : pd.DataFrame
        PCA projections with Euclidean centroid distances.
    df_scores : pd.DataFrame
        Stage 1 cosine similarity scores table.

    Returns
    -------
    pd.DataFrame with consolidated independent metrics.
    """
    # Merge on sample_id
    score_cols = ["sample_id", "cosine_similarity", "similarity_score", "is_zero_deviation"]
    available_score_cols = [c for c in score_cols if c in df_scores.columns]
    merged_scores = df_scores[available_score_cols].rename(
        columns={
            "cosine_similarity": "stage1_cosine_similarity",
            "similarity_score": "stage1_similarity_score",
            "is_zero_deviation": "stage1_is_zero_deviation",
        }
    )

    summary = pd.merge(df_pca_distances, merged_scores, on="sample_id", how="left")
    summary["data_notes"] = DATA_NOTES

    # Organize clean column order
    key_cols = [
        "sample_id",
        "genotype",
        "day",
        "treatment",
        "replicate",
        "PC1",
        "PC2",
        "PC3",
        "explained_variance_PC1",
        "explained_variance_PC2",
        "explained_variance_PC3",
        "euclidean_dist_to_ctl_d90_centroid",
        "euclidean_dist_to_ds_d90_centroid",
        "stage1_cosine_similarity",
        "stage1_similarity_score",
        "data_notes",
    ]
    final_cols = [c for c in key_cols if c in summary.columns]
    remaining = [c for c in summary.columns if c not in final_cols]
    return summary[final_cols + remaining]


def run_stage2_pipeline(output_dir: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Execute full Stage 2 real transcriptomic phenotyping pipeline and write outputs.

    Outputs written:
    - gse256142_stage2_pca.csv
    - gse256142_marker_panel.csv
    - gse256142_phenotype_summary.csv

    Returns
    -------
    (df_pca, df_markers, df_summary, pca_summary)
    """
    out_dir = Path(output_dir) if output_dir is not None else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load locked inputs
    df_norm, df_meta, df_sig, df_scores = load_stage2_data(out_dir)

    # 2. Compute exploratory PCA
    df_pca, pca_summary = compute_transcriptomic_pca(df_norm, df_meta, df_sig, n_components=3)

    # 3. Compute Euclidean centroid distances in PCA space
    df_pca_dist = compute_centroid_distances(df_pca)

    # 4. Extract verified marker gene panel
    df_markers = extract_marker_gene_panel(df_norm, df_meta, df_sig, VERIFIED_MARKERS)

    # 5. Generate consolidated phenotype summary (independent metrics)
    df_summary = generate_phenotype_summary(df_pca_dist, df_scores)

    # 6. Save tables
    pca_path = out_dir / "gse256142_stage2_pca.csv"
    marker_path = out_dir / "gse256142_marker_panel.csv"
    summary_path = out_dir / "gse256142_phenotype_summary.csv"

    df_pca_dist.to_csv(pca_path, index=False)
    df_markers.to_csv(marker_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    return df_pca_dist, df_markers, df_summary, pca_summary


if __name__ == "__main__":
    print("=== Mind in a Dish: Stage 2 Real GSE256142 Transcriptomic Phenotyping ===")
    print()

    # Step 1: Run pipeline
    print("[Step 1] Executing real-data Stage 2 pipeline on processed GSE256142 data...")
    df_pca, df_markers, df_summary, pca_summary = run_stage2_pipeline()

    print(f"  PCA feature space: {pca_summary['n_features_used']} disease-signature genes across {pca_summary['n_samples']} samples.")
    print(f"  Explained variance ratios: PC1={pca_summary['explained_variance_ratios'][0]:.3f}, "
          f"PC2={pca_summary['explained_variance_ratios'][1]:.3f}, "
          f"PC3={pca_summary['explained_variance_ratios'][2]:.3f} "
          f"(Cumulative: {pca_summary['cumulative_explained_variance']:.3f})")
    print(f"  Selection dependency: {PCA_SELECTION_NOTE}")
    print()

    # Step 2: Display PCA coordinates & centroid distances
    print("[Step 2] Sample-level PCA coordinates & descriptive Euclidean distances:")
    display_cols = [
        "sample_id", "genotype", "day", "treatment",
        "PC1", "PC2",
        "euclidean_dist_to_ctl_d90_centroid",
        "euclidean_dist_to_ds_d90_centroid",
        "stage1_similarity_score",
    ]
    print(df_summary[display_cols].to_string(index=False))
    print()

    # Step 3: Display marker gene panel summary
    print(f"[Step 3] Canonical Marker Gene Panel ({len(df_markers)} markers verified):")
    marker_display = [
        "gene_name", "canonical_role", "present_in_matrix",
        "in_5527_disease_signature", "d90_sig_log2fc",
        "mean_CTL_d90_untreated", "mean_DS_d90_untreated", "mean_DS_d90_VPA",
    ]
    print(df_markers[marker_display].to_string(index=False))
    print()

    # Step 4: Verification checks
    print("[Step 4] Running automated validation checks...")
    assert len(df_pca) == 14, f"Expected 14 samples in PCA output, got {len(df_pca)}"
    assert len(df_summary) == 14, f"Expected 14 samples in summary output, got {len(df_summary)}"
    assert len(df_markers) == len(VERIFIED_MARKERS), f"Expected {len(VERIFIED_MARKERS)} markers, got {len(df_markers)}"
    assert df_markers["present_in_matrix"].all(), "All 18 canonical markers should be present in the normalized matrix"

    # Confirm no composite AI score exists
    forbidden_composite_cols = ["composite_score", "ai_score", "predicted_probability", "disease_probability"]
    for col in forbidden_composite_cols:
        assert col not in df_summary.columns, f"Forbidden composite column '{col}' found in summary!"

    print("  PASSED: 14 samples mapped across all 3 components.")
    print("  PASSED: All 18 canonical markers mapped cleanly without synthetic substitutions.")
    print("  PASSED: Metric independence verified (no composite score or probability generated).")
    print("  PASSED: Output CSVs written to data/processed/.")
    print()
    print("=== ALL STAGE 2 REAL-DATA PHENOTYPING CHECKS PASSED ===")
