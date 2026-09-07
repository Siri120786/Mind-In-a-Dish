# Data Sources — per stage

Goal for everyone: pull a **small slice** (hundreds of rows, not the full dataset) and save it into `data/raw/`. Nobody needs the entire database — that will only slow your laptop down and eat build time.

---

## Stage 1 — Donor Selection (Person A)

**Source:** DepMap Portal (cell-line metadata + expression)
**Link:** https://depmap.org/portal/download/
**What to grab:** `Model.csv` (cell-line metadata) + a slice of expression data (`OmicsExpressionProteinCodingGenesTPMLogp1.csv` — just filter to ~20-50 rows/cell lines after download, don't process the whole file)
**Fallback if DepMap access/format is a hassle:** Human Cell Atlas (https://www.humancellatlas.org/) has downloadable reference expression sets too — either works, pick whichever loads cleanly for you first.
**Output needed by end of stage:** a CSV with columns like `cell_line_id, tissue_origin, gene_1, gene_2, ... gene_n`

---

## Stage 2 — Phenotyping (Person B)

**Source:** Allen Institute Cell Types Database (electrophysiology)
**Link:** https://celltypes.brain-map.org/data or via the AllenSDK (`pip install allensdk`)
**What to grab:** A handful of electrophysiology sweep recordings (raw trace + spike times) — the AllenSDK has example notebooks for pulling single-cell ephys data, start from their quickstart.
**Fallback:** OpenNeuro (https://openneuro.org/) — search for a small EEG dataset, use it as a stand-in signal source if Allen's format is slow to work with.
**Output needed by end of stage:** a set of labeled traces (disease-like vs. healthy-like — you'll need to define this label yourself, e.g. based on a known seizure/epilepsy dataset if available, or synthetically inject an anomaly into a healthy trace to create your "disease-like" class for the demo)

---

## Stage 3 — Digital Twin (Person C)

**Source:** LINCS L1000 (via CLUE.io or GEO)
**Link:** https://clue.io/ (requires free account) or GEO accession `GSE92742` / `GSE70138`
**What to grab:** A small slice of drug perturbation signatures — CLUE.io's data portal lets you query/download a subset rather than the full 20,000+ compound set. Aim for ~20-50 compounds to start.
**Output needed by end of stage:** a table of `compound_id, gene_1, gene_2, ... gene_n` (expression signature per compound) to compare against the disease signature from Stage 1/2

---

## Stage 4 — Drug Prediction (Person D)

**Source:** GDSC (Genomics of Drug Sensitivity in Cancer)
**Link:** https://www.cancerrxgene.org/downloads/bulk_download
**What to grab:** `GDSC2_fitted_dose_response` (drug + cell-line + IC50/sensitivity) — filter down to your Stage 1 cell lines and a matching set of compounds if possible, so the whole pipeline's data is at least loosely consistent.
**Output needed by end of stage:** a table of `drug_id, cell_line_id, sensitivity_score` to train the ranking model on

---

## Important: keep IDs consistent across stages

Where possible, try to use the **same handful of cell lines and compounds** across Stage 1, 3, and 4 — even loosely matched by name is fine for a demo. This is what makes the final pipeline feel like one coherent story instead of four disconnected demos. Flag it in the group chat on day 1 once everyone's picked their initial data slice, so you can sanity-check the overlap together.
