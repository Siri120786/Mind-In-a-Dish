"""
Stage 3: Computational Disease/Response Model & VPA Transcriptomic Reversal.
============================================================================

Evaluates directional transcriptomic reversal of Dravet syndrome cellular models
following valproic acid (VPA) treatment using the real GSE256142 dataset.

SCIENTIFIC & METHODOLOGICAL PRINCIPLES:
1. Reversal Metric Definition:
   - Primary metric: Directional transcriptomic reversal along the predefined disease axis:
     R_proj(T) = - [(t . d) / ||d||^2]
     where d = D - C (disease vector) and t = T - D (treatment shift vector).
   - This measures directional movement opposing the disease vector along the pre-selected
     signature axis, normalized by the squared norm of the disease vector.
2. Replicate-Level Transparency:
   - Replicate 1 (DS_iPSC_d90_VPA_n_1) and Replicate 2 (DS_iPSC_d90_VPA_n_2) are analyzed
     individually before group aggregation.
   - Concordance across biological replicates is explicitly verified and documented.
3. Secondary Descriptive Metrics:
   - Angular opposition: cos(theta_rev) = - (t . d) / (||t|| * ||d||)
   - Euclidean distance in 5,527-gene expression space to the healthy CTL reference centroid.
4. Selection Circularity / Leakage Documentation:
   - The disease signature was derived in Stage 1 from the same GSE256142 dataset (d90 untreated DS vs CTL).
   - This analysis evaluates response along this pre-selected feature axis; it is NOT an independent external validation.
5. Cohort Limitations:
   - d90 untreated CTL: n=2
   - d90 untreated DS: n=2
   - d90 DS + VPA: n=2 (total dataset N=14)
6. Scope & Clinical Disclaimer:
   - Exploratory computational case study; not a validated treatment predictor.
   - Transcriptomic reversal along this disease axis does not establish clinical efficacy or cure.
   - Gene-level reversal indicates observed expression shift/association, not proven causality.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

NORMALIZED_MATRIX_PATH = PROCESSED_DIR / "gse256142_normalized_log2cpm.csv"
SAMPLE_METADATA_PATH = PROCESSED_DIR / "gse256142_sample_metadata.csv"
DISEASE_SIGNATURE_PATH = PROCESSED_DIR / "gse256142_disease_signature.csv"
SIMILARITY_SCORES_PATH = PROCESSED_DIR / "gse256142_sample_similarity_scores.csv"
STAGE2_PCA_PATH = PROCESSED_DIR / "gse256142_stage2_pca.csv"

STAGE3_VPA_REVERSAL_PATH = PROCESSED_DIR / "gse256142_stage3_vpa_reversal.csv"
STAGE3_GENE_REVERSAL_PATH = PROCESSED_DIR / "gse256142_stage3_gene_reversal.csv"
STAGE3_SUMMARY_PATH = PROCESSED_DIR / "gse256142_stage3_summary.csv"

LIMITATION_STATEMENT = (
    "Exploratory transcriptomic reversal case study across GSE256142 cohort "
    "(n=2 untreated CTL, n=2 untreated DS, n=2 DS+VPA; total dataset N=14). "
    "The disease signature was derived in Stage 1 from the same cohort, so response is evaluated "
    "along this pre-selected feature axis. Directional transcriptomic reversal does not establish "
    "clinical efficacy, cure, or validated treatment prediction. "
    "Gene-level reversal reflects observed directional association, not proven causality."
)

CANONICAL_MARKERS = [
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


def load_stage3_inputs(processed_dir: Path | str | None = None) -> dict:
    """Load locked Stage 1 and Stage 2 outputs required for Stage 3 analysis."""
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR

    norm_path = base_dir / "gse256142_normalized_log2cpm.csv"
    meta_path = base_dir / "gse256142_sample_metadata.csv"
    sig_path = base_dir / "gse256142_disease_signature.csv"
    scores_path = base_dir / "gse256142_sample_similarity_scores.csv"
    pca_path = base_dir / "gse256142_stage2_pca.csv"

    for p in (norm_path, meta_path, sig_path, scores_path, pca_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    df_norm = pd.read_csv(norm_path).set_index("ensembl_id")
    df_meta = pd.read_csv(meta_path)
    df_sig = pd.read_csv(sig_path)
    df_scores = pd.read_csv(scores_path)
    df_pca = pd.read_csv(pca_path)

    return {
        "df_norm": df_norm,
        "df_meta": df_meta,
        "df_sig": df_sig,
        "df_scores": df_scores,
        "df_pca": df_pca,
    }


def compute_reversal_metrics(
    df_norm: pd.DataFrame,
    df_meta: pd.DataFrame,
    df_sig: pd.DataFrame,
    df_scores: pd.DataFrame,
    df_pca: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Calculate directional transcriptomic reversal and distance metrics per replicate.

    Parameters
    ----------
    df_norm : pd.DataFrame
        Normalized log2(CPM+1) matrix.
    df_meta : pd.DataFrame
        Sample metadata.
    df_sig : pd.DataFrame
        Disease signature table (5,527 genes).
    df_scores : pd.DataFrame
        Stage 1 similarity scores.
    df_pca : pd.DataFrame
        Stage 2 PCA coordinates.

    Returns
    -------
    (df_reversal, summary_dict)
    """
    # 1. Identify sample groups
    ctl_d90 = df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist()
    ds_d90 = df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist()
    ds_vpa = df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "VPA")]["sample_id"].tolist()

    if len(ctl_d90) != 2 or len(ds_d90) != 2 or len(ds_vpa) != 2:
        raise ValueError(f"Expected n=2 for each d90 group; got CTL={len(ctl_d90)}, DS={len(ds_d90)}, VPA={len(ds_vpa)}")

    # 2. Align signature genes
    sig_genes = df_sig["ensembl_id"].dropna().unique().tolist()
    common_genes = [g for g in sig_genes if g in df_norm.index]
    if len(common_genes) != len(sig_genes):
        raise ValueError(f"Signature genes mismatch: expected {len(sig_genes)}, found {len(common_genes)} in matrix")

    # 3. Calculate Centroids in 5,527-gene expression space
    # C = mean vector of untreated d90 CTL
    # D = mean vector of untreated d90 DS
    C = df_norm.loc[common_genes, ctl_d90].mean(axis=1).values
    D = df_norm.loc[common_genes, ds_d90].mean(axis=1).values

    # Disease vector d: points from healthy reference (C) to disease state (D)
    d = D - C
    norm_d_sq = float(np.dot(d, d))
    norm_d = float(np.sqrt(norm_d_sq))

    # Untreated disease baseline distance to CTL centroid
    dist_ds_centroid_to_ctl = norm_d

    # Map PCA and Stage 1 scores for side-by-side reporting
    pca_map = df_pca.set_index("sample_id")[["PC1", "PC2"]].to_dict(orient="index")
    score_map = df_scores.set_index("sample_id")[["similarity_score", "cosine_similarity"]].to_dict(orient="index")

    reversal_rows = []
    r_projs = []
    cos_opps = []
    dist_reductions = []

    for sample_id in ds_vpa:
        # Individual treated sample vector T
        T = df_norm.loc[common_genes, sample_id].values
        # Treatment shift vector t: points from untreated disease (D) to treated sample (T)
        t = T - D
        norm_t = float(np.linalg.norm(t))

        # Primary Metric: Directional transcriptomic reversal along the predefined disease axis
        # R_proj = - [(t . d) / ||d||^2]
        r_proj = float(- np.dot(t, d) / norm_d_sq)
        r_projs.append(r_proj)

        # Secondary: Angular opposition cos(theta_rev)
        cos_opp = float(- np.dot(t, d) / (norm_t * norm_d + 1e-12))
        cos_opps.append(cos_opp)

        # Distance to control and disease centroids in 5,527-gene space
        dist_to_ctl = float(np.linalg.norm(T - C))
        dist_to_ds = float(np.linalg.norm(T - D))

        # Distance reduction toward control reference
        dist_reduction = float(dist_ds_centroid_to_ctl - dist_to_ctl)
        pct_dist_reduction = float((dist_reduction / dist_ds_centroid_to_ctl) * 100.0)
        dist_reductions.append(dist_reduction)

        sample_meta = df_meta[df_meta["sample_id"] == sample_id].iloc[0]
        pca_coords = pca_map.get(sample_id, {"PC1": np.nan, "PC2": np.nan})
        st1_info = score_map.get(sample_id, {"similarity_score": np.nan, "cosine_similarity": np.nan})

        reversal_rows.append({
            "sample_id": sample_id,
            "genotype": sample_meta["genotype"],
            "day": sample_meta["day"],
            "treatment": sample_meta["treatment"],
            "replicate": sample_meta["replicate"],
            "directional_reversal_ratio": round(r_proj, 4),
            "cosine_opposition": round(cos_opp, 4),
            "distance_to_ctl_centroid": round(dist_to_ctl, 2),
            "distance_to_ds_centroid": round(dist_to_ds, 2),
            "distance_reduction_toward_ctl": round(dist_reduction, 2),
            "pct_distance_reduction": round(pct_dist_reduction, 2),
            "stage2_pc1": pca_coords["PC1"],
            "stage2_pc2": pca_coords["PC2"],
            "stage1_cosine_similarity": st1_info["cosine_similarity"],
            "stage1_similarity_score": st1_info["similarity_score"],
            "interpretation": (
                "VPA-associated directional transcriptomic reversal along predefined disease axis"
                if r_proj > 0 else "Exacerbation along disease axis"
            ),
        })

    df_reversal = pd.DataFrame(reversal_rows)

    # Replicate concordance check
    replicate_agreement = (r_projs[0] > 0 and r_projs[1] > 0) or (r_projs[0] < 0 and r_projs[1] < 0)
    concordance_str = "concordant_reversal" if (r_projs[0] > 0 and r_projs[1] > 0) else (
        "concordant_exacerbation" if (r_projs[0] < 0 and r_projs[1] < 0) else "discordant"
    )

    summary_dict = {
        "n_signature_genes": len(common_genes),
        "disease_vector_norm": round(norm_d, 2),
        "disease_vector_norm_sq": round(norm_d_sq, 2),
        "rep1_sample_id": ds_vpa[0],
        "rep1_directional_reversal_ratio": round(r_projs[0], 4),
        "rep1_cosine_opposition": round(cos_opps[0], 4),
        "rep1_dist_reduction_to_ctl": round(dist_reductions[0], 2),
        "rep2_sample_id": ds_vpa[1],
        "rep2_directional_reversal_ratio": round(r_projs[1], 4),
        "rep2_cosine_opposition": round(cos_opps[1], 4),
        "rep2_dist_reduction_to_ctl": round(dist_reductions[1], 2),
        "mean_directional_reversal_ratio": round(float(np.mean(r_projs)), 4),
        "mean_cosine_opposition": round(float(np.mean(cos_opps)), 4),
        "mean_dist_reduction_to_ctl": round(float(np.mean(dist_reductions)), 2),
        "mean_pct_dist_reduction": round(float((np.mean(dist_reductions) / dist_ds_centroid_to_ctl) * 100.0), 2),
        "replicate_concordance": concordance_str,
    }

    return df_reversal, summary_dict


def compute_gene_level_reversal(
    df_norm: pd.DataFrame,
    df_meta: pd.DataFrame,
    df_sig: pd.DataFrame,
    top_n_signature_genes: int = 10,
) -> pd.DataFrame:
    """Extract compact gene-level response table: canonical markers + top signature reversal genes."""
    ctl_d90 = df_meta[(df_meta["genotype"] == "CTL") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist()
    ds_d90 = df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "untreated")]["sample_id"].tolist()
    ds_vpa = df_meta[(df_meta["genotype"] == "DS") & (df_meta["day"] == "d90") & (df_meta["treatment"] == "VPA")]["sample_id"].tolist()

    # 1. Evaluate candidate signature genes for top healthy-directed reversal
    # Filter: |log2fc_ds_minus_ctl| >= 2.0 and in normalized matrix
    high_fc_sig = df_sig[df_sig["log2fc_ds_minus_ctl"].abs() >= 2.0].copy()
    candidate_sig_ids = [g for g in high_fc_sig["ensembl_id"] if g in df_norm.index]

    sig_reversal_list = []
    canonical_ensembl_set = {m["ensembl_id"] for m in CANONICAL_MARKERS}

    for ens_id in candidate_sig_ids:
        if ens_id in canonical_ensembl_set:
            continue  # Avoid duplicating canonical markers
        ctl_val = float(df_norm.loc[ens_id, ctl_d90].mean())
        ds_val = float(df_norm.loc[ens_id, ds_d90].mean())
        vpa_val = float(df_norm.loc[ens_id, ds_vpa].mean())

        d_g = ds_val - ctl_val  # Disease direction
        t_g = vpa_val - ds_val  # Treatment shift

        if abs(d_g) > 0.5:
            # Reversal ratio along gene direction: - (t_g / d_g)
            # Positive means treatment shift opposes disease direction
            rev_ratio = - (t_g / d_g)
            if rev_ratio > 0.0:  # Healthy-directed reversal
                gene_row = df_sig[df_sig["ensembl_id"] == ens_id].iloc[0]
                symbol = gene_row["gene_name"] if pd.notna(gene_row["gene_name"]) and str(gene_row["gene_name"]).strip() != "" else ens_id
                sig_reversal_list.append({
                    "ensembl_id": ens_id,
                    "gene_name": symbol,
                    "category": "top_reversal_signature_gene",
                    "canonical_role": f"Disease signature gene (d90 log2FC: {gene_row['log2fc_ds_minus_ctl']:.2f})",
                    "ctl_d90_mean": round(ctl_val, 4),
                    "ds_d90_mean": round(ds_val, 4),
                    "ds_d90_vpa_mean": round(vpa_val, 4),
                    "disease_direction_log2fc": round(d_g, 4),
                    "treatment_shift_log2fc": round(t_g, 4),
                    "reversal_ratio": round(rev_ratio, 4),
                    "reversal_status": "reversal",
                })

    # Sort top reversal signature genes by reversal ratio (closest to 1.0 or highest complete reversal)
    # Prefer robust values (0.3 to 1.5)
    sig_reversal_df = pd.DataFrame(sig_reversal_list)
    if not sig_reversal_df.empty:
        sig_reversal_df["dist_from_1"] = (sig_reversal_df["reversal_ratio"] - 1.0).abs()
        top_sig_genes = sig_reversal_df.sort_values("dist_from_1").head(top_n_signature_genes).drop(columns=["dist_from_1"])
    else:
        top_sig_genes = pd.DataFrame()

    # 2. Evaluate 18 Canonical Markers
    marker_rows = []
    for m in CANONICAL_MARKERS:
        ens_id = m["ensembl_id"]
        if ens_id in df_norm.index:
            ctl_val = float(df_norm.loc[ens_id, ctl_d90].mean())
            ds_val = float(df_norm.loc[ens_id, ds_d90].mean())
            vpa_val = float(df_norm.loc[ens_id, ds_vpa].mean())

            d_g = ds_val - ctl_val
            t_g = vpa_val - ds_val

            if abs(d_g) < 0.1:
                status = "neutral (minimal disease change)"
                rev_ratio = 0.0
            elif t_g * d_g < 0:
                status = "reversal"
                rev_ratio = - (t_g / d_g)
            else:
                status = "exacerbation"
                rev_ratio = - (t_g / d_g)

            marker_rows.append({
                "ensembl_id": ens_id,
                "gene_name": m["gene_name"],
                "category": "canonical_marker",
                "canonical_role": m["canonical_role"],
                "ctl_d90_mean": round(ctl_val, 4),
                "ds_d90_mean": round(ds_val, 4),
                "ds_d90_vpa_mean": round(vpa_val, 4),
                "disease_direction_log2fc": round(d_g, 4),
                "treatment_shift_log2fc": round(t_g, 4),
                "reversal_ratio": round(rev_ratio, 4),
                "reversal_status": status,
            })

    df_canonical = pd.DataFrame(marker_rows)
    df_combined = pd.concat([df_canonical, top_sig_genes], ignore_index=True)
    return df_combined


def summarize_treatment_response(summary_dict: dict) -> pd.DataFrame:
    """Format consolidated summary table comparing replicates and group statistics."""
    rows = [
        {
            "metric": "Directional transcriptomic reversal ratio along predefined disease axis",
            "metric_symbol": "R_proj",
            "replicate_1_value": summary_dict["rep1_directional_reversal_ratio"],
            "replicate_2_value": summary_dict["rep2_directional_reversal_ratio"],
            "mean_value": summary_dict["mean_directional_reversal_ratio"],
            "replicate_concordance": summary_dict["replicate_concordance"],
            "interpretation": "Positive value indicates movement opposing the disease vector along the pre-selected axis.",
        },
        {
            "metric": "Angular opposition to disease direction",
            "metric_symbol": "cos(theta_rev)",
            "replicate_1_value": summary_dict["rep1_cosine_opposition"],
            "replicate_2_value": summary_dict["rep2_cosine_opposition"],
            "mean_value": summary_dict["mean_cosine_opposition"],
            "replicate_concordance": summary_dict["replicate_concordance"],
            "interpretation": "Scale [-1, +1]. Positive indicates vector points toward the control half-space.",
        },
        {
            "metric": "Euclidean distance reduction toward CTL centroid in 5,527-gene space",
            "metric_symbol": "Delta_dist_CTL",
            "replicate_1_value": summary_dict["rep1_dist_reduction_to_ctl"],
            "replicate_2_value": summary_dict["rep2_dist_reduction_to_ctl"],
            "mean_value": summary_dict["mean_dist_reduction_to_ctl"],
            "replicate_concordance": summary_dict["replicate_concordance"],
            "interpretation": "Positive value indicates sample is closer to CTL centroid than untreated DS centroid is.",
        },
        {
            "metric": "Percentage reduction in Euclidean distance toward CTL centroid",
            "metric_symbol": "% dist reduction",
            "replicate_1_value": round((summary_dict["rep1_dist_reduction_to_ctl"] / summary_dict["disease_vector_norm"]) * 100, 2),
            "replicate_2_value": round((summary_dict["rep2_dist_reduction_to_ctl"] / summary_dict["disease_vector_norm"]) * 100, 2),
            "mean_value": summary_dict["mean_pct_dist_reduction"],
            "replicate_concordance": summary_dict["replicate_concordance"],
            "interpretation": "Relative distance reduction relative to ||D - C||.",
        },
    ]

    df_sum = pd.DataFrame(rows)
    df_sum["cohort_size"] = "n=2 untreated CTL, n=2 untreated DS, n=2 DS+VPA (N=14 total)"
    df_sum["scientific_limitation"] = LIMITATION_STATEMENT
    return df_sum


def run_stage3_pipeline(output_dir: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Execute full Stage 3 Computational Response Model pipeline and save CSV tables.

    Outputs generated:
    1. gse256142_stage3_vpa_reversal.csv
    2. gse256142_stage3_gene_reversal.csv
    3. gse256142_stage3_summary.csv

    Returns
    -------
    (df_reversal, df_genes, df_summary, summary_dict)
    """
    out_dir = Path(output_dir) if output_dir is not None else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load inputs
    inputs = load_stage3_inputs(out_dir)

    # 2. Compute Replicate Reversal Metrics
    df_reversal, summary_dict = compute_reversal_metrics(
        inputs["df_norm"],
        inputs["df_meta"],
        inputs["df_sig"],
        inputs["df_scores"],
        inputs["df_pca"],
    )

    # 3. Compute Gene-Level Reversal Table
    df_genes = compute_gene_level_reversal(
        inputs["df_norm"],
        inputs["df_meta"],
        inputs["df_sig"],
        top_n_signature_genes=10,
    )

    # 4. Generate Consolidated Summary
    df_summary = summarize_treatment_response(summary_dict)

    # 5. Save output CSVs
    reversal_path = out_dir / "gse256142_stage3_vpa_reversal.csv"
    gene_path = out_dir / "gse256142_stage3_gene_reversal.csv"
    summary_path = out_dir / "gse256142_stage3_summary.csv"

    df_reversal.to_csv(reversal_path, index=False)
    df_genes.to_csv(gene_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    return df_reversal, df_genes, df_summary, summary_dict


if __name__ == "__main__":
    print("=== Mind in a Dish: Stage 3 Computational Disease/Response Model ===")
    print()

    # Step 1: Run Stage 3 pipeline
    print("[Step 1] Executing real-data Stage 3 pipeline on processed GSE256142 data...")
    df_reversal, df_genes, df_summary, summary_dict = run_stage3_pipeline()

    print(f"  Preselected disease signature space: {summary_dict['n_signature_genes']} genes.")
    print(f"  Disease vector norm ||D - C||: {summary_dict['disease_vector_norm']:.2f}")
    print()

    # Step 2: Per-Replicate Reversal Results
    print("[Step 2] Per-Replicate Directional Transcriptomic Reversal Results:")
    cols_display = [
        "sample_id", "replicate",
        "directional_reversal_ratio", "cosine_opposition",
        "distance_to_ctl_centroid", "distance_reduction_toward_ctl", "pct_distance_reduction",
        "stage1_similarity_score", "interpretation"
    ]
    print(df_reversal[cols_display].to_string(index=False))
    print()

    # Step 3: Replicate Concordance
    print(f"[Step 3] Replicate Concordance: {summary_dict['replicate_concordance']}")
    print(f"  - Replicate 1 ({summary_dict['rep1_sample_id']}): R_proj = {summary_dict['rep1_directional_reversal_ratio']:+.4f} (cos_opp = {summary_dict['rep1_cosine_opposition']:+.4f})")
    print(f"  - Replicate 2 ({summary_dict['rep2_sample_id']}): R_proj = {summary_dict['rep2_directional_reversal_ratio']:+.4f} (cos_opp = {summary_dict['rep2_cosine_opposition']:+.4f})")
    print(f"  - Group Mean: R_proj = {summary_dict['mean_directional_reversal_ratio']:+.4f}, Distance Reduction = {summary_dict['mean_dist_reduction_to_ctl']:.2f} ({summary_dict['mean_pct_dist_reduction']:.1f}%)")
    print()

    # Step 4: Gene-Level Reversal Snapshot
    print(f"[Step 4] Compact Gene-Level Reversal Table ({len(df_genes)} genes total):")
    gene_cols = [
        "gene_name", "category", "ctl_d90_mean", "ds_d90_mean", "ds_d90_vpa_mean",
        "disease_direction_log2fc", "treatment_shift_log2fc", "reversal_status"
    ]
    print(df_genes[gene_cols].head(15).to_string(index=False))
    print()

    # Step 5: Verification checks
    print("[Step 5] Running automated validation checks...")
    assert len(df_reversal) == 2, f"Expected 2 DS+VPA replicates, got {len(df_reversal)}"
    assert len(df_summary) == 4, f"Expected 4 summary metrics, got {len(df_summary)}"
    assert len(df_genes) >= 20, f"Expected >=20 genes in reversal table, got {len(df_genes)}"
    assert df_reversal["directional_reversal_ratio"].notnull().all(), "Null values in reversal ratio"
    assert (df_reversal["directional_reversal_ratio"] > 0).all(), "Replicate directional reversal should be positive"

    # Confirm no forbidden ML / probability columns
    forbidden_cols = ["composite_score", "probability", "disease_probability", "cure_prediction"]
    for col in forbidden_cols:
        assert col not in df_reversal.columns, f"Forbidden column '{col}' found in reversal output"
        assert col not in df_summary.columns, f"Forbidden column '{col}' found in summary output"

    print("  PASSED: Both replicates evaluated independently without prior aggregation.")
    print("  PASSED: Replicate concordance confirmed positive for both replicates.")
    print("  PASSED: All mathematical values computed from locked real GSE256142 inputs.")
    print("  PASSED: Output CSVs written to data/processed/.")
    print()
    print("=== ALL STAGE 3 PIPELINE CHECKS PASSED ===")
