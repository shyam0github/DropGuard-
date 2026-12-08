"""Streamlit demo.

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

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
# streamlit puts only the script's directory on sys.path; joblib needs the package to unpickle.
sys.path.insert(0, str(ROOT / "src"))

from manetids.features.schema import FEATURE_COLUMNS, LABEL_NAME_COL  # noqa: E402

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "artifacts" / "models"
REPORT = ROOT / "artifacts" / "reports" / "model_comparison.csv"
CLASS_NAMES = {3: ["normal", "blackhole", "grayhole"], 2: ["normal", "malicious"]}
TOP_K = 5
IMPORTANCE_FALLBACK = ["xgboost", "random_forest", "decision_tree"]


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


def importances(model) -> np.ndarray | None:
    est = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    return getattr(est, "feature_importances_", None)


def top_features(model) -> tuple[list[str], str]:
    """Selected model's importances, else borrow from any tree model on disk."""
    candidates = [("selected model", model)] + [
        (name, load_model(str(MODEL_DIR / f"{name}.joblib"))) for name in IMPORTANCE_FALLBACK
        if (MODEL_DIR / f"{name}.joblib").exists()
    ]
    for source, m in candidates:
        imp = importances(m)
        if imp is not None and len(imp) == len(FEATURE_COLUMNS):
            return [FEATURE_COLUMNS[i] for i in np.argsort(imp)[::-1][:TOP_K]], source
    return FEATURE_COLUMNS[:TOP_K], "schema order"


st.set_page_config(page_title="MANET Attack Detection", layout="wide")
st.title("MANET packet-dropping attack detection")

# 1. Sidebar
datasets = sorted(DATA_DIR.glob("*.csv"))
models = sorted(MODEL_DIR.glob("*.joblib"))
if not datasets or not models:
    st.error(f"Need a CSV in {DATA_DIR} and a .joblib in {MODEL_DIR}. Run featurize and train.")
    st.stop()
data_path = st.sidebar.selectbox("Scenario", datasets, format_func=lambda p: p.name)
model_path = st.sidebar.selectbox(
    "Model", models, format_func=lambda p: p.stem,
    index=next((i for i, p in enumerate(models) if p.stem == "xgboost"), 0),
)
df = load_csv(str(data_path))
model = load_model(str(model_path))
names = CLASS_NAMES.get(len(model.classes_), [str(c) for c in model.classes_])

# 2. Overview
st.header("Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Runs", df["run_id"].nunique())
c3.metric("Nodes per run", int(df.groupby("run_id")["node_id"].nunique().max()))
left, right = st.columns([1, 2])
left.subheader("Class balance")
left.bar_chart(df[LABEL_NAME_COL].value_counts())
right.subheader("Held-out test metrics")
if REPORT.exists():
    report = pd.read_csv(REPORT).set_index("model")
    cols = ["f1_macro", "f1_blackhole", "f1_grayhole", "false_positive_rate_on_congested",
            "roc_auc_ovr"]
    right.dataframe(report[cols].style.format("{:.3f}").highlight_max(
        subset=cols[:3] + cols[4:], color="#c8e6c9"), width="stretch")
else:
    right.info(f"No report at {REPORT}; run train.")

# 3. Per-node view
st.header("Per-node view")
run = st.selectbox("Run", sorted(df["run_id"].unique()))
run_df = df[df["run_id"] == run].sort_values(["node_id", "window"])
proba = model.predict_proba(run_df[FEATURE_COLUMNS])
mean_proba = pd.DataFrame(proba, index=run_df.index).groupby(run_df["node_id"]).mean()
nodes = pd.DataFrame({
    "predicted": [names[i] for i in mean_proba.to_numpy().argmax(axis=1)],
    "confidence": mean_proba.max(axis=1),
    "obs_fwd_ratio": run_df.groupby("node_id")["obs_fwd_ratio"].mean(),
    "true_label": run_df.groupby("node_id")[LABEL_NAME_COL].agg(lambda s: s.mode()[0]),
    "windows": run_df.groupby("node_id").size(),
})
nodes.index.name = "node_id"


def highlight(row: pd.Series) -> list[str]:
    bad = row["predicted"] != "normal"
    return ["background-color: #ffcdd2" if bad else ""] * len(row)


st.dataframe(nodes.style.apply(highlight, axis=1).format(
    {"confidence": "{:.2f}", "obs_fwd_ratio": "{:.2f}"}), width="stretch")
node = st.selectbox("Node", nodes.index)
st.line_chart(run_df[run_df["node_id"] == node].set_index("window")["obs_fwd_ratio"])

# 4. Live scoring
st.header("Live scoring")
features, source = top_features(model)
st.caption(f"Top {TOP_K} features by importance ({source}); sliders start at node {node}'s "
           "median; the other features stay fixed there.")
row = run_df.loc[run_df["node_id"] == node, FEATURE_COLUMNS].median().to_frame().T
for feat in features:
    lo, hi = float(df[feat].min()), float(df[feat].max())
    if hi <= lo:
        hi = lo + 1.0
    row[feat] = st.slider(feat, lo, hi, float(row[feat].iloc[0]))
p = model.predict_proba(row[FEATURE_COLUMNS])[0]
k = int(p.argmax())
st.subheader(f"Predicted: {names[k]} (p = {p[k]:.2f})")
st.bar_chart(pd.Series(p, index=names, name="probability"))
