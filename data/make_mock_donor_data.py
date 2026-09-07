"""
Generates a small, realistic-looking synthetic dataset for Stage 1 (Donor Selection).

Why synthetic first: real DepMap/Human Cell Atlas data needs an account and slower
setup. This gets Stage 1 fully working today. Swap in real data later by replacing
this file's output with a real CSV in the same shape -- score_donors() in
stage1_donor_selection.py does not need to change.

Run with: python data/make_mock_donor_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

OUT_DIR = Path(__file__).resolve().parent / "processed"
OUT_DIR.mkdir(exist_ok=True)

N_GENES = 20
GENE_COLS = [f"gene_{i+1}" for i in range(N_GENES)]

# The "disease signature" -- a reference expression pattern for our target disease
# (Early-onset epilepsy, per the project). In reality this would come from
# published disease-associated expression data; here it's a fixed synthetic vector.
disease_signature = np.random.normal(loc=1.0, scale=0.3, size=N_GENES)
disease_signature[:5] += 2.0  # first 5 genes strongly "disease-associated"
pd.Series(disease_signature, index=GENE_COLS).to_csv(OUT_DIR / "disease_signature.csv")

# Candidate cell lines. Some are built to closely resemble the disease signature
# (so scoring produces a believable ranked spread), others are built to be
# less similar -- this mirrors what real biological variation looks like.
cell_lines = [
    {"cell_line_id": "CL-014", "tissue_origin": "Cortical neuron (iPSC)", "closeness": 0.95},
    {"cell_line_id": "CL-027", "tissue_origin": "Cortical neuron (iPSC)", "closeness": 0.80},
    {"cell_line_id": "CL-009", "tissue_origin": "Hippocampal neuron (iPSC)", "closeness": 0.70},
    {"cell_line_id": "CL-033", "tissue_origin": "Cortical neuron (iPSC)", "closeness": 0.55},
    {"cell_line_id": "CL-041", "tissue_origin": "Hippocampal neuron (iPSC)", "closeness": 0.40},
    {"cell_line_id": "CL-058", "tissue_origin": "Cortical neuron (iPSC)", "closeness": 0.25},
]

rows = []
for cl in cell_lines:
    noise_scale = (1 - cl["closeness"]) * 1.5 + 0.1
    profile = disease_signature * cl["closeness"] + np.random.normal(0, noise_scale, N_GENES)
    row = {"cell_line_id": cl["cell_line_id"], "tissue_origin": cl["tissue_origin"]}
    row.update({gene: val for gene, val in zip(GENE_COLS, profile)})
    rows.append(row)

cell_line_df = pd.DataFrame(rows)
cell_line_df.to_csv(OUT_DIR / "cell_lines.csv", index=False)

print(f"Wrote {OUT_DIR / 'disease_signature.csv'}")
print(f"Wrote {OUT_DIR / 'cell_lines.csv'}")
print(cell_line_df[["cell_line_id", "tissue_origin"]])
