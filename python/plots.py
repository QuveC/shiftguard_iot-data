import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import CLASSES

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CLASS_COLORS = {0: "#0aac23", 1: "#fbb315", 2: "#dc3c3d"}
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0f4a96"]

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def _bar_labels(ax, bars):
    for b in bars:
        ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=TEXT, xytext=(0, 2), textcoords="offset points")


def model_comparison(comparison, path):
    sets = list(comparison)
    names = list(comparison[sets[0]])
    bars = [("wajah", "acak", "Random split (too optimistic)"), ("wajah", "blok_waktu", "Time block, same person (optimistic)"),
            ("wajah", "kelompok", "Cross-person, face features")]
    if "wajah-terkalibrasi" in comparison:
        bars.append(("wajah-terkalibrasi", "kelompok", "Cross-person, calibrated face"))
    x = np.arange(len(names))
    w = 0.8 / len(bars)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    for i, (fs, key, label) in enumerate(bars):
        b = ax.bar(x + (i - (len(bars) - 1) / 2) * w, [comparison[fs][n][key]["f1_macro"] for n in names], w - 0.02, color=SERIES[i], label=label)
        if key == "kelompok":
            _bar_labels(ax, b)
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro F1")
    ax.set_title("Macro F1 per model by validation scheme")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax = axes[1]
    w2 = 0.8 / len(sets)
    for i, fs in enumerate(sets):
        b = ax.bar(x + (i - (len(sets) - 1) / 2) * w2, [comparison[fs][n]["kelompok"]["recall_bahaya"] for n in names], w2 - 0.02,
                   color=SERIES[2 + i], label=f"Feature set {fs}")
        _bar_labels(ax, b)
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("DANGER recall")
    ax.set_title("DANGER class recall (cross-person validation)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ablation(results, model_name, path):
    names = list(results)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(2.2 * len(names) + 1.5, 4))
    w = 0.38
    b1 = ax.bar(x - w / 2, [results[n]["kelompok"]["f1_macro"] for n in names], w - 0.02, color=SERIES[0], label="Cross-person (primary)")
    b2 = ax.bar(x + w / 2, [results[n]["acak"]["f1_macro"] for n in names], w - 0.02, color=SERIES[1], label="Random split (too optimistic)")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x, [f"Feature set\n{n}" for n in names])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro F1")
    ax.set_title(f"Feature ablation – {model_name}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion(cm, title, path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("biru", BLUES)
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    names = [CLASSES[c] for c in sorted(CLASSES)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, data, sub, fmt in [(axes[0], cm, "Window count", "{:.0f}"), (axes[1], norm, "Normalized per row (recall)", "{:.2f}")]:
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if norm[i, j] > 0.6 else TEXT)
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        ax.set_xlabel("Model prediction")
        ax.set_ylabel("True label")
        ax.set_title(sub)
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def permutation(imp, path, title):
    items = sorted(imp.items(), key=lambda kv: kv[1]["mean"])
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(items) + 1.2))
    ax.barh([k for k, _ in items], [v["mean"] for _, v in items], xerr=[v["std"] for _, v in items],
            color=SERIES[0], height=0.6, error_kw={"ecolor": MUTED, "lw": 1})
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Macro F1 drop when a feature is shuffled")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def smoothing_timeline(y, raw, smooth, title, path, window_s=3.0):
    t = np.arange(len(y)) * window_s / 60.0
    fig, ax = plt.subplots(figsize=(10, 3.4))
    rows = [("True label", y, 2.0), ("Raw prediction", raw, 1.0), ("3-window voting", smooth, 0.0)]
    for name, seq, base in rows:
        for c, color in CLASS_COLORS.items():
            m = seq == c
            ax.bar(t[m], 0.8, width=window_s / 60.0, bottom=base + 0.1, color=color, align="edge", linewidth=0)
    ax.set_yticks([0.5, 1.5, 2.5], [r[0] for r in rows[::-1]])
    ax.set_xlabel("Time since start of test data (minutes)")
    ax.set_title(title)
    ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in sorted(CLASSES)]
    ax.legend(handles, [CLASSES[c] for c in sorted(CLASSES)], loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def feature_boxes(df, features, path, title):
    groups = list(df["session_id"].unique()) if "session_id" in df else [None]
    fig, axes = plt.subplots(1, len(features), figsize=(3.1 * len(features), 3.6))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, features):
        pos, data, colors = [], [], []
        for gi, g in enumerate(groups):
            sub = df if g is None else df[df["session_id"] == g]
            for c in sorted(CLASSES):
                pos.append(gi * 4 + c)
                data.append(sub.loc[sub["label"] == c, f].to_numpy())
                colors.append(CLASS_COLORS[c])
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                        medianprops={"color": TEXT})
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ax.set_xticks([gi * 4 + 1 for gi in range(len(groups))], [str(g) for g in groups])
        ax.set_title(f)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in sorted(CLASSES)]
    fig.legend(handles, [CLASSES[c] for c in sorted(CLASSES)], loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def calibration(y, proba, path, title, bins=5):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Perfect calibration")
    for c in sorted(CLASSES):
        p = proba[:, c]
        t = (y == c).astype(float)
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        xs = [p[idx == b].mean() for b in range(bins) if (idx == b).sum() >= 5]
        ys = [t[idx == b].mean() for b in range(bins) if (idx == b).sum() >= 5]
        ax.plot(xs, ys, marker="o", ms=6, lw=2, color=CLASS_COLORS[c], label=CLASSES[c])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Model predicted probability")
    ax.set_ylabel("Proportion of actual events")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
