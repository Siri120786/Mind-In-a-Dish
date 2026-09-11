import streamlit as st
import pandas as pd
from pathlib import Path

from src.stage1_donor_selection import score_donors


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Mind in a Dish",
    page_icon="🧠",
    layout="wide"
)


# ---------------------------------------------------------
# Find our data folder
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.title("🧠 Mind in a Dish")

st.caption(
    "AI-assisted disease modeling: "
    "Cell Model Selection → Phenotyping → Digital Twin → Drug Prediction"
)


# ---------------------------------------------------------
# Disease selection
# ---------------------------------------------------------

disease = st.selectbox(
    "Target disease",
    ["Early-onset epilepsy"]
)


# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Cell Model Selection",
        "2. AI Phenotyping",
        "3. Digital Twin",
        "4. Drug Prediction"
    ]
)


# =========================================================
# STAGE 1
# =========================================================

with tab1:

    st.header("Stage 1 — AI-Assisted Cell Model Selection")

    st.write(
        "Rank candidate cellular models according to how closely "
        "their gene-expression profile matches the target disease signature."
    )

    # Load data
    cell_lines = pd.read_csv(
        DATA_DIR / "cell_lines.csv"
    )

    disease_signature = pd.read_csv(
        DATA_DIR / "disease_signature.csv",
        index_col=0
    ).values.flatten()

    # Run scoring
    ranked = score_donors(
        disease_signature,
        cell_lines
    )

    # Top result
    top_pick = ranked.iloc[0]

    st.success(
        f"Top candidate: {top_pick['cell_line_id']} "
        f"with a similarity score of {top_pick['score']}"
    )

    # Display ranking
    st.subheader("Candidate ranking")

    st.dataframe(
        ranked,
        use_container_width=True,
        hide_index=True
    )

    # Explanation
    st.info(
        "Similarity score ranges from 0–100. "
        "A higher score means the candidate's expression profile "
        "is more similar to the reference disease signature. "
        "This score is not a probability or diagnosis."
    )


# =========================================================
# STAGE 2
# =========================================================

with tab2:

    st.header("Stage 2 — AI Phenotyping")

    st.info(
        "Coming next: analyze neural activity and identify "
        "healthy-like vs disease-like phenotypes."
    )


# =========================================================
# STAGE 3
# =========================================================

with tab3:

    st.header("Stage 3 — Digital Twin")

    st.info(
        "Coming next: build a computational disease model "
        "that can simulate responses to interventions."
    )


# =========================================================
# STAGE 4
# =========================================================

with tab4:

    st.header("Stage 4 — Drug Prediction")

    st.info(
        "Coming next: rank promising drug candidates "
        "using biological and drug-response data."
    )