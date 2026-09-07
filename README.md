# Mind in a Dish — Prototype

AI pipeline: Donor Selection → Phenotyping → Digital Twin → Drug Prediction.

## Team

| Person | Owns | Branch |
|---|---|---|
| Person A | Stage 1 — Donor Selection + data setup | `stage1-donor` |
| Person B | Stage 2 — Phenotyping | `stage2-phenotyping` |
| Person C | Stage 3 — Digital Twin | `stage3-twin` |
| Person D | Stage 4 — Drug Prediction + dashboard integration | `stage4-drug` |

See `CONTRIBUTING.md` for the git workflow and `DATA_SOURCES.md` for what to download for your stage.

## Timeline (ideathon Friday)

- **Mon (today):** repo + env setup, pick data slices, start building stages independently
- **Tue:** build stage functions against real/mock data, daily 15-min check-in
- **Wed:** first integration pass — merge branches into `main`, wire into `app.py`
- **Thu:** polish, add "Refine Twin" stretch goal if time allows, rehearse the demo
- **Fri:** buffer + pitch

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the dashboard (once stages are filled in)

```bash
streamlit run app.py
```

## Folder guide

```
data/raw/          -> downloaded reference data slices, untouched
data/processed/    -> cleaned/joined data ready for each stage to use
models/            -> saved trained model files (.pkl) so app.py doesn't retrain on every run
src/
  utils.py                    -> shared helpers (loading data, saving/loading models)
  stage1_donor_selection.py   -> cosine similarity scoring, no training
  stage2_phenotyping.py       -> feature extraction + RandomForest classifier (real training)
  stage3_digital_twin.py      -> connectivity mapping (similarity), optional regression later
  stage4_drug_prediction.py   -> regression/XGBoost on GDSC slice (real training)
notebooks/         -> optional scratch space for exploring data before writing stage code
app.py              -> Streamlit dashboard, ties all 4 stages into tabs
requirements.txt
```

## Build order (recommended)

1. Data setup (`data/raw`, `data/processed`)
2. Stage 1 — donor selection
3. Stage 4 — drug prediction
4. Stage 3 — digital twin
5. Stage 2 — phenotyping
6. `app.py` — wire everything into the dashboard
7. Optional: "Refine Twin" retraining button
