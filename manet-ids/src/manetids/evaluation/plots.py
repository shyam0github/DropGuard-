"""Figures for the report.

Every function saves a 300-dpi PNG into cfg paths.figure_dir and returns its
path. Matplotlib only, one chart per figure, no seaborn styling calls that
depend on a global theme.

    plot_model_comparison(results_df, out_dir)      grouped bars, f1 per model
    plot_confusion(y_true, y_pred, labels, out_dir) normalised confusion matrix
    plot_feature_importance(model, names, out_dir)  top 12 features, horizontal
    plot_condition_sweep(sweep_df, out_dir)         f1 vs each swept parameter
    plot_congestion_tradeoff(results_df, out_dir)   recall vs congested-FPR
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DPI = 300
TOP_FEATURES = 12
# Okabe-Ito: distinguishable under common colour-vision deficiencies.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#999999"]


def _figure(**kwargs):
    """pyplot-free Figure so saving never depends on a GUI backend."""
    from matplotlib.figure import Figure

    return Figure(constrained_layout=True, **kwargs)


def _save(fig, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=DPI)
    return path


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def plot_model_comparison(results_df, out_dir: str | Path) -> Path:
    series = [
        ("f1_macro", "Macro F1"),
        ("f1_blackhole", "Blackhole F1"),
        ("f1_grayhole", "Grayhole F1"),
    ]
    series = [(c, label) for c, label in series if results_df[c].notna().any()]
    models = results_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.8 / len(series)

    fig = _figure(figsize=(9, 5))
    ax = fig.subplots()
    for i, (col, label) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        ax.bar(x + offset, results_df[col], width, label=label, color=PALETTE[i])
    ax.set_xticks(x, models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (held-out nodes)")
    ax.set_title("Model comparison")
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    return _save(fig, out_dir, "model_comparison.png")


def plot_confusion(y_true, y_pred, labels, out_dir: str | Path) -> Path:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)

    fig = _figure(figsize=(5.5, 5))
    ax = fig.subplots()
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n(n={cm[i, j]})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Share of true class")
    return _save(fig, out_dir, "confusion_matrix.png")


def plot_feature_importance(model, feature_names, out_dir: str | Path) -> Path:
    est = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if not hasattr(est, "feature_importances_"):
        raise ValueError(f"{type(est).__name__} exposes no feature_importances_")
    importances = np.asarray(est.feature_importances_, dtype=float)
    top = np.argsort(importances)[::-1][:TOP_FEATURES][::-1]

    fig = _figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.barh([feature_names[i] for i in top], importances[top], color=PALETTE[0])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(top)} features")
    _style(ax)
    return _save(fig, out_dir, "feature_importance.png")


def plot_condition_sweep(sweep_df, out_dir: str | Path) -> Path:
    params = list(dict.fromkeys(sweep_df["parameter"]))
    models = list(dict.fromkeys(sweep_df["model"]))
    fig = _figure(figsize=(4 * len(params), 4))
    axes = np.atleast_1d(fig.subplots(1, len(params), sharey=True))
    for ax, param in zip(axes, params):
        sub = sweep_df[sweep_df["parameter"] == param]
        for i, model in enumerate(models):
            m = sub[sub["model"] == model].sort_values("value")
            ax.plot(m["value"], m["f1_macro"], marker="o", label=model, color=PALETTE[i])
        ax.set_xlabel(param)
        ax.set_ylim(0, 1.05)
        _style(ax)
    axes[0].set_ylabel("Macro F1")
    axes[-1].legend(frameon=False)
    fig.suptitle("Macro F1 across network conditions")
    return _save(fig, out_dir, "condition_sweep.png")


def plot_congestion_tradeoff(results_df, out_dir: str | Path) -> Path:
    fig = _figure(figsize=(6.5, 5))
    ax = fig.subplots()
    for i, row in enumerate(results_df.itertuples()):
        ax.scatter(row.false_positive_rate_on_congested, row.recall_macro, s=70,
                   color=PALETTE[i % len(PALETTE)], zorder=3)
        ax.annotate(row.model, (row.false_positive_rate_on_congested, row.recall_macro),
                    textcoords="offset points", xytext=(16, 16 if i % 2 == 0 else -28), fontsize=9,
                    color=PALETTE[i % len(PALETTE)],
                    arrowprops={"arrowstyle": "-", "color": PALETTE[i % len(PALETTE)], "lw": 0.8})
    ax.set_xlabel("False-positive rate on congested honest nodes (lower is better)")
    ax.set_ylabel("Macro recall (higher is better)")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Detection vs. congestion false alarms")
    ax.grid(alpha=0.25)
    _style(ax)
    return _save(fig, out_dir, "congestion_tradeoff.png")
