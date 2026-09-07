"""
Mind in a Dish — Streamlit dashboard
Ties Stage 1-4 together into one page with four tabs.

Run with: streamlit run app.py

TODO: wire this up only after all four src/stageN files are implemented.
"""

import streamlit as st

st.set_page_config(page_title="Mind in a Dish", layout="wide")

st.title("Mind in a Dish")
st.caption("AI pipeline: Donor Selection -> Phenotyping -> Digital Twin -> Drug Prediction")

disease = st.selectbox("Target disease", ["Early-onset epilepsy"])  # TODO: expand list

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Donor Selection", "2. Phenotyping", "3. Digital Twin", "4. Drug Prediction"]
)

with tab1:
    st.write("TODO: call stage1_donor_selection.score_donors() and show ranked table")

with tab2:
    st.write("TODO: call stage2_phenotyping.predict_trace() and show trace + classification")

with tab3:
    st.write("TODO: call stage3_digital_twin.reversal_score() for a selected drug")

with tab4:
    st.write("TODO: call stage4_drug_prediction.rank_drugs() and show leaderboard")
