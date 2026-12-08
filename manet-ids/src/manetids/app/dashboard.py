"""Streamlit demo.  [TO IMPLEMENT -- PHASE 4]

Four sections, in this order:
  1. Sidebar: pick a scenario CSV from data/processed and a trained model from
     artifacts/models.
  2. Overview: row counts, class balance, headline test metrics from
     artifacts/reports/model_comparison.csv.
  3. Per-node view: table of nodes in the selected run with predicted class,
     confidence and observed forwarding ratio; malicious predictions
     highlighted. A node picker shows that node's forwarding ratio over
     windows as a line chart.
  4. Live scoring: a slider for each of the five most important features,
     feeding the model and printing the predicted class and probability.

Run with: streamlit run src/manetids/app/dashboard.py
Keep it under 150 lines. No training in the app -- load joblib artifacts only.
"""

import streamlit as st

st.set_page_config(page_title="MANET Attack Detection", layout="wide")
st.title("MANET packet-dropping attack detection")
st.info("Phase 4: dashboard not implemented yet.")
