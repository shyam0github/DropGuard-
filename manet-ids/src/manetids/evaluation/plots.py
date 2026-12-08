"""Figures for the report.

Every function saves a 300-dpi PNG into cfg paths.figure_dir and returns its
path. Matplotlib only, one chart per figure, no seaborn styling calls that
depend on a global theme.

    plot_model_comparison(results_df, out_dir)      grouped bars, f1 per model
    plot_confusion(y_true, y_pred, labels, out_dir) normalised confusion matrix
    plot_feature_importance(model, names, out_dir)  top 12 features, horizontal
    plot_condition_sweep(sweep_df, out_dir)         f1 vs each swept parameter
    plot_congestion_tradeoff(results_df, out_dir)   recall vs congested-FPR

Figures are drawn at their printed size (HALF_WIDTH inches wide, one column of
a two-column page) so 7-8 pt text stays 7-8 pt in the report; nothing relies
on being scaled down.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DPI = 300
TOP_FEATURES = 12
HALF_WIDTH = 3.5  # inches
# Okabe-Ito: distinguishable under common colour-vision deficiencies.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#999999"]
INK = "#222222"
MUTED = "#666666"

# Applied per figure through rc_context, never globally.
_RC = {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 8.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
}


def _rc():
    import matplotlib

    return matplotlib.rc_context(_RC)


def _figure(height: float, width: float = HALF_WIDTH):
    """pyplot-free Figure so saving never depends on a GUI backend."""
    from matplotlib.figure import Figure

    return Figure(figsize=(width, height), constrained_layout=True)


def _save(fig, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=DPI, facecolor="white")
    return path


def _style(ax, grid_axis: str | None = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)


def _label_positions(xs, ys, gap: float, x_reach: float = 0.1, dx: float = 0.035):
    """Right-hand label anchors for scatter points that never overlap.

    Points close in both x and y share one label column and are stacked at
    least `gap` apart. Near-ties in y put the right-most point's label lowest,
    so leader lines from the left pass above it rather than through its text.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    order = sorted(range(len(xs)), key=lambda i: (round(ys[i] / (gap / 2)), -xs[i]))
    groups: list[list[int]] = []
    for i in order:
        for g in groups:
            if any(abs(xs[i] - xs[j]) < x_reach and abs(ys[i] - ys[j]) < 2 * gap for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    lx, ly = np.empty_like(xs), np.empty_like(ys)
    for g in groups:
        placed: list[float] = []
        for j in g:
            placed.append(ys[j] if not placed else max(ys[j], placed[-1] + gap))
        # Re-centre so the stack sits on its points instead of drifting up.
        shift = (np.mean(placed) - ys[g].mean()) * 0.5
        lx[g] = xs[g].max() + dx
        ly[g] = np.asarray(placed) - shift
    return lx, ly


def plot_model_comparison(results_df, out_dir: str | Path) -> Path:
    series = [
        ("f1_macro", "Macro"),
        ("f1_blackhole", "Blackhole"),
        ("f1_grayhole", "Grayhole"),
    ]
    series = [(c, label) for c, label in series if results_df[c].notna().any()]
    models = results_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.84 / len(series)

    with _rc():
        fig = _figure(height=2.7)
        ax = fig.subplots()
        for i, (col, label) in enumerate(series):
            offset = (i - (len(series) - 1) / 2) * width
            ax.bar(x + offset, results_df[col], width, label=label, color=PALETTE[i],
                   edgecolor="white", linewidth=0.4)
        ax.set_xticks(x, models, rotation=30, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1 on held-out nodes")
        # Legend in its own row between title and plot so it can never cover a bar.
        ax.set_title("Model comparison", loc="left", pad=16)
        ax.legend(frameon=False, ncols=len(series), loc="lower left", bbox_to_anchor=(0, 1),
                  borderaxespad=0.2, borderpad=0, handlelength=1, columnspacing=1)
        _style(ax)
        return _save(fig, out_dir, "model_comparison.png")


def plot_confusion(y_true, y_pred, labels, out_dir: str | Path) -> Path:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)

    with _rc():
        fig = _figure(height=3.0)
        ax = fig.subplots()
        im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels, rotation=90, va="center")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (row-normalised)", loc="left")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{norm[i, j]:.2f}\nn={cm[i, j]}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else INK, fontsize=7)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85, aspect=25)
        cbar.set_label("Share of true class")
        cbar.outline.set_visible(False)
        return _save(fig, out_dir, "confusion_matrix.png")


def plot_feature_importance(model, feature_names, out_dir: str | Path) -> Path:
    est = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if not hasattr(est, "feature_importances_"):
        raise ValueError(f"{type(est).__name__} exposes no feature_importances_")
    importances = np.asarray(est.feature_importances_, dtype=float)
    top = np.argsort(importances)[::-1][:TOP_FEATURES][::-1]

    with _rc():
        fig = _figure(height=3.2)
        ax = fig.subplots()
        ax.barh([feature_names[i] for i in top], importances[top], height=0.7, color=PALETTE[0])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Importance")
        ax.set_title(f"Top {len(top)} features", loc="left")
        _style(ax, grid_axis="x")
        return _save(fig, out_dir, "feature_importance.png")


def plot_condition_sweep(sweep_df, out_dir: str | Path) -> Path:
    params = list(dict.fromkeys(sweep_df["parameter"]))
    models = list(dict.fromkeys(sweep_df["model"]))
    ncols = min(2, len(params))
    nrows = int(np.ceil(len(params) / ncols))

    with _rc():
        fig = _figure(height=0.4 + 1.55 * nrows)
        axes = np.atleast_1d(fig.subplots(nrows, ncols, sharey=True, squeeze=False)).ravel()
        for ax, param in zip(axes, params):
            sub = sweep_df[sweep_df["parameter"] == param]
            for i, model in enumerate(models):
                m = sub[sub["model"] == model].sort_values("value")
                ax.plot(m["value"], m["f1_macro"], marker="o", label=model, color=PALETTE[i])
                # +/- 1 std over seeds: a gap inside the band is noise, not a trend.
                if "f1_macro_std" in m and m["f1_macro_std"].notna().any():
                    ax.fill_between(m["value"], m["f1_macro"] - m["f1_macro_std"],
                                    m["f1_macro"] + m["f1_macro_std"], color=PALETTE[i],
                                    alpha=0.15, linewidth=0)
            # Dotted config keys are long; the leaf name is enough under a panel.
            ax.set_xlabel(str(param).rsplit(".", 1)[-1])
            ax.set_ylim(0, 1)
            _style(ax)
        for ax in axes[len(params):]:
            ax.set_visible(False)
        for ax in axes[::ncols]:
            ax.set_ylabel("Macro F1")
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=len(models),
                   loc="outside lower center", handlelength=1.5)
        fig.suptitle("Macro F1 across network conditions", x=0.02, ha="left")
        return _save(fig, out_dir, "condition_sweep.png")


def plot_congestion_tradeoff(results_df, out_dir: str | Path) -> Path:
    fpr = results_df["false_positive_rate_on_congested"].to_numpy(dtype=float)
    recall = results_df["recall_macro"].to_numpy(dtype=float)
    y_lo = min(0.5, np.floor(np.nanmin(recall) * 10) / 10)
    label_x, label_y = _label_positions(fpr, recall, gap=(1.04 - y_lo) * 0.055)

    with _rc():
        fig = _figure(height=3.0)
        ax = fig.subplots()
        # Every point is named directly, so one colour; identity lives in the label.
        ax.scatter(fpr, recall, s=22, color=PALETTE[0], edgecolor="white", linewidth=0.6,
                   zorder=3)
        for name, x, y, lx, ly in zip(results_df["model"], fpr, recall, label_x, label_y):
            ax.annotate(name, (x, y), xytext=(lx, ly), textcoords="data", fontsize=7,
                        va="center", color=INK, zorder=2,
                        arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.5,
                                    "shrinkA": 1, "shrinkB": 3})
        ax.set_xlabel("FPR on congested honest nodes (lower is better)")
        ax.set_ylabel("Macro recall (higher is better)")
        ax.set_xlim(-0.02, 1.0)
        ax.set_ylim(y_lo, 1.04)
        ax.set_title("Detection vs. congestion false alarms", loc="left")
        ax.grid(color="#e5e5e5", linewidth=0.5)
        ax.set_axisbelow(True)
        _style(ax, grid_axis=None)
        return _save(fig, out_dir, "congestion_tradeoff.png")
