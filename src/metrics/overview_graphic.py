"""Graphical overview of BEAT-AF: four bands, pictograms and arrows, in the house style.

The schematic is drawn on one figure-wide canvas; the small plots inside it are real analysis
output (a recorded ECG straddling an AF onset, a decoded probability stream, false episodes per
method, and the headline table), so nothing in the figure is illustrative only.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

C = {"data": "#1f77b4", "model": "#2e9e3e", "decode": "#f07f16", "eval": "#00868b"}
FILL = {"data": "#eaf2fa", "model": "#e8f5e9", "decode": "#fdf0e2", "eval": "#e3f1f2"}
INK, MUTED, PALE = "#141414", "#5a6470", "#c8ced6"
AF_C = "#8c6d1f"


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 1.0,
                         "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                         "xtick.major.size": 2.4, "ytick.major.size": 2.4, "savefig.dpi": 500})


def band(ax, y0, h, key, label):
    ax.add_patch(FancyBboxPatch((0.064, y0), 0.928, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc="white", ec=C[key], lw=1.6, zorder=1))
    ax.add_patch(FancyBboxPatch((0.006, y0), 0.052, h, boxstyle="round,pad=0,rounding_size=0.010",
                                fc=C[key], ec=C[key], lw=1.0, zorder=1))
    ax.text(0.032, y0 + h / 2, label, ha="center", va="center", fontsize=11.5, color="white",
            fontweight="bold", rotation=90, zorder=2)


def box(ax, x, y, w, h, key, title=None, fill=False, fs=8.6):
    """A rounded card; the title sits inside the top edge so nothing straddles a border."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.010",
                                fc=FILL[key] if fill else "white", ec=C[key], lw=1.2, zorder=2))
    if title:
        ax.text(x + w / 2, y + h - 0.015, title, ha="center", va="center", fontsize=fs,
                color=C[key], zorder=4)


def arrow(ax, x0, x1, y, key):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=20, lw=3.0,
                                 color=C[key], shrinkA=0, shrinkB=0, zorder=4))


def panel(fig, x, y, w, h):
    a = fig.add_axes([x, y, w, h], zorder=3)
    a.set_facecolor("white")
    a.tick_params(labelsize=6.2, pad=1.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    return a


def build(d, cfg, out=None):
    style()
    fig = plt.figure(figsize=(7.1, 8.3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    fig.text(0.006, 0.990, "BEAT-AF: boundary- and episode-aware atrial fibrillation tracking",
             fontsize=10.5, fontweight="bold", color=INK, va="top")

    wc, mc, lc, ec = cfg["windows"], cfg["model"], cfg["loss"], cfg["evaluation"]
    t2, ns = d["t2int"], d["nsrdb"]
    num = lambda v: float(v.split(" [")[0]) if isinstance(v, str) else float(v)

    # ==================================================================== DATA
    band(ax, 0.762, 0.200, "data", "DATA")
    box(ax, 0.086, 0.788, 0.206, 0.138, "data", "preprocessing", fill=True, fs=9.0)
    for k, tx in enumerate([f"resample to {cfg['signal']['target_fs']} Hz",
                            f"causal {cfg['signal']['bandpass_hz'][0]}-"
                            f"{cfg['signal']['bandpass_hz'][1]:g} Hz band-pass",
                            "validity + noise masking", "per-window robust norm."]):
        ax.text(0.099, 0.884 - k * 0.021, "- " + tx, fontsize=7.2, color=INK, va="center", zorder=4)
    ax.text(0.189, 0.774, "LTAFDB / AFDB / NSRDB", ha="center", fontsize=7.6, color=MUTED, zorder=3)

    arrow(ax, 0.298, 0.344, 0.857, "data")

    box(ax, 0.352, 0.788, 0.630, 0.138, "data", "past-only window")
    a = panel(fig, 0.372, 0.812, 0.592, 0.070)
    sig = np.asarray(d["ecg_long"], float)
    sig = (sig - np.median(sig)) / (6 * np.std(sig) + 1e-9)
    t = np.linspace(0, 12, len(sig))
    cut = 12 * d["ecg_long_split"]
    m = t <= cut
    f = float(d["ecg_long_split"])
    a.plot(t[m], np.clip(sig[m], -1, 1), lw=0.8, color=INK)
    a.plot(t[~m], np.clip(sig[~m], -1, 1), lw=0.8, color=PALE)
    a.axvline(cut, color=INK, lw=1.0, ls="--")
    a.text(f / 2, 1.06, "observed past", transform=a.transAxes, ha="center", fontsize=7.8, color=INK)
    a.text(f + (1 - f) / 2, 1.06, "future (not available)", transform=a.transAxes, ha="center",
           fontsize=7.8, color="#9aa3ad")
    a.text(f, -0.17, "current time $t$", transform=a.transAxes, ha="center", va="top",
           fontsize=7.2, color=INK)
    a.set(xlim=(0, 12), ylim=(-1.25, 1.25))
    a.set_axis_off()
    ax.text(0.667, 0.774, f"decisions use past windows only: $K$ = {wc['K']}, $L$ = {wc['L_s']} s, "
                          f"stride $S$ = {wc['S_s']} s",
            ha="center", fontsize=7.6, color=INK, zorder=3)

    # =================================================================== MODEL
    band(ax, 0.520, 0.226, "model", "MODEL")
    box(ax, 0.084, 0.556, 0.190, 0.162, "model", "residual CNN encoder")
    for k in range(5):
        ax.add_patch(Rectangle((0.112 + k * 0.010, 0.602 + k * 0.009), 0.086, 0.048,
                               fc=FILL["model"], ec=C["model"], lw=0.9, zorder=3))
    ax.text(0.179, 0.578, "-".join(str(w) for w in mc["encoder_widths"]) + " channels",
            ha="center", fontsize=7.2, color=INK, zorder=4)
    ax.text(0.179, 0.564, "GN + GELU, stride 2", ha="center", fontsize=6.8, color=MUTED, zorder=4)

    arrow(ax, 0.280, 0.318, 0.636, "model")

    box(ax, 0.324, 0.556, 0.186, 0.162, "model", "unidirectional GRU")
    for k, cx in enumerate((0.358, 0.417, 0.476)):
        ax.add_patch(FancyBboxPatch((cx - 0.023, 0.628), 0.046, 0.034,
                                    boxstyle="round,pad=0,rounding_size=0.008",
                                    fc=FILL["model"], ec=C["model"], lw=0.9, zorder=3))
        ax.text(cx, 0.645, ["$h_{t-2S}$", "$h_{t-S}$", "$h_t$"][k], ha="center", va="center",
                fontsize=6.8, zorder=4)
        if k:
            ax.add_patch(FancyArrowPatch((cx - 0.036, 0.645), (cx - 0.025, 0.645),
                                         arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                         color=C["model"], zorder=4))
    ax.plot([0.476, 0.476, 0.358], [0.628, 0.612, 0.612], lw=1.0, color=C["model"], zorder=3,
            solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((0.358, 0.612), (0.358, 0.626), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.0, color=C["model"], zorder=3))
    ax.text(0.417, 0.590, f"hidden {mc['gru_hidden']}, carried forward", ha="center",
            fontsize=6.4, color=INK, zorder=4)
    ax.text(0.417, 0.573, "no future window is ever read", ha="center", fontsize=6.0,
            color=MUTED, zorder=4)

    arrow(ax, 0.516, 0.554, 0.636, "model")

    box(ax, 0.560, 0.556, 0.124, 0.162, "model", "three heads")
    for k, tx in enumerate(["state  $p_t$", "onset  $p^{on}_t$", "offset  $p^{off}_t$"]):
        ax.add_patch(FancyBboxPatch((0.574, 0.652 - k * 0.036), 0.096, 0.028,
                                    boxstyle="round,pad=0,rounding_size=0.008",
                                    fc=FILL["model"], ec=C["model"], lw=0.9, zorder=3))
        ax.text(0.622, 0.666 - k * 0.036, tx, ha="center", va="center", fontsize=7.0, zorder=4)
    ax.text(0.622, 0.568, "shared trunk", ha="center", fontsize=6.8, color=MUTED, zorder=4)

    arrow(ax, 0.690, 0.728, 0.636, "model")

    box(ax, 0.734, 0.556, 0.250, 0.162, "model", "joint objective (Eq. 23)")
    terms = [("$L_{state}$", "soft occupancy BCE", "1"),
             ("$L_{tr}$", "focal onset / offset", f"{lc['lambda_tr']:g}"),
             ("$L_{burden}$", "chunk burden Huber", f"{lc['lambda_B']:g}"),
             ("$L_{topo}$", "total-variation count", f"{lc['lambda_T']:g}"),
             ("$L_{smooth}$", "stable-region penalty", f"{lc['lambda_S']:g}")]
    for k, (sym, desc, lam) in enumerate(terms):
        y = 0.682 - k * 0.0245
        ax.text(0.742, y, sym, fontsize=7.0, va="center", color=INK, zorder=4)
        ax.text(0.802, y, desc, fontsize=6.6, va="center", color=MUTED, zorder=4)
        ax.text(0.976, y, rf"$\lambda$={lam}", fontsize=6.6, va="center", ha="right",
                color=C["model"], zorder=4)
    ax.text(0.859, 0.560, "one backward pass, no post-hoc stage", ha="center", fontsize=6.4,
            color=MUTED, zorder=4)
    ax.text(0.528, 0.534, "trained end to end on past-only windows: the boundary and burden terms "
                          "shape the episode structure, not just the frame labels",
            ha="center", fontsize=7.4, color=INK, zorder=3)

    # ================================================================== DECODE
    band(ax, 0.268, 0.238, "decode", "DECODE")
    box(ax, 0.082, 0.318, 0.236, 0.162, "decode", "causal state decoder")
    ax.text(0.200, 0.444, r"$s_t=\alpha\,s_{t-S}+(1-\alpha)\,\mathrm{logit}\,p^{cal}_t$",
            ha="center", va="center", fontsize=7.0, color=INK, zorder=4)
    for cx, lab, w in ((0.124, "non-AF", 0.062), (0.198, "U", 0.038), (0.272, "AF", 0.048)):
        ax.add_patch(Ellipse((cx, 0.404), w, 0.030, fc=FILL["decode"], ec=C["decode"], lw=1.1, zorder=3))
        ax.text(cx, 0.404, lab, ha="center", va="center", fontsize=7.0, zorder=4)
    for x0, x1 in ((0.157, 0.176), (0.220, 0.246)):
        ax.add_patch(FancyArrowPatch((x0, 0.404), (x1, 0.404), arrowstyle="-|>", mutation_scale=10,
                                     lw=1.2, color=C["decode"], zorder=4))
    ax.add_patch(FancyArrowPatch((0.272, 0.388), (0.124, 0.388), connectionstyle="arc3,rad=-0.38",
                                 arrowstyle="-|>", mutation_scale=10, lw=1.2, color=C["decode"], zorder=3))
    ax.text(0.200, 0.348, "confirm over $K_{on}$ / $K_{off}$ decisions,", ha="center",
            fontsize=6.6, color=INK, zorder=4)
    ax.text(0.200, 0.332, "then $D_{min}$ suppression and merging", ha="center",
            fontsize=6.6, color=MUTED, zorder=4)

    arrow(ax, 0.326, 0.362, 0.399, "decode")

    box(ax, 0.370, 0.318, 0.204, 0.162, "decode", "episode metrics", fill=True)
    for k, tx in enumerate(["AF episode count", "AF burden per record", "false episodes / 24 h",
                            "fragmentation index", "merging index", "onset / offset delay"]):
        ax.text(0.385, 0.438 - k * 0.0205, "- " + tx, fontsize=7.2, color=INK, va="center", zorder=4)
    ax.text(0.472, 0.302, f"one-to-one Hungarian matching, IoU $\\geq$ {ec['eta']:.2f}", ha="center",
            fontsize=7.2, color=MUTED, zorder=3)

    arrow(ax, 0.582, 0.618, 0.399, "decode")

    dec = d["decoded"]
    a = panel(fig, 0.666, 0.408, 0.298, 0.058)
    a.plot(dec["t"], dec["p"], lw=0.5, color=C["decode"])
    for x0, x1 in dec["true"]:
        a.add_patch(Rectangle((x0, 1.16), x1 - x0, 0.22, color=AF_C, lw=0, clip_on=False))
    for x0, x1 in dec["pred"]:
        a.add_patch(Rectangle((x0, -0.42), x1 - x0, 0.22, color=C["decode"], lw=0, clip_on=False))
    a.text(-0.028, 1.27, "reference", transform=a.get_yaxis_transform(), fontsize=6.4, color=AF_C,
           ha="right", va="center")
    a.text(-0.028, -0.31, "decoded", transform=a.get_yaxis_transform(), fontsize=6.4,
           color=C["decode"], ha="right", va="center")
    a.set(xlim=(0, 60), ylim=(-0.46, 1.40), yticks=[0, 1], xticks=[0, 15, 30, 45, 60])
    a.set_xlabel("time (min)", fontsize=7.0, labelpad=1)
    a.text(0.5, 1.44, f"decoded stream, held-out record {dec['record']}", transform=a.transAxes,
           ha="center", fontsize=7.8, color=C["decode"])

    meth = ["RR-rule", "Independent CNN", "CNN-GRU state", "Ordinary hysteresis", "BEAT-AF"]
    a = panel(fig, 0.666, 0.306, 0.298, 0.056)
    vals = [num(t2.loc[m, "fe24"]) for m in meth]
    a.bar(range(5), vals, color=[C["eval"] if m == "BEAT-AF" else C["decode"] for m in meth],
          edgecolor="#b3651d", lw=0.7)
    a.set_yscale("log")
    a.set(xticks=range(5), ylim=(1, 1600))
    a.set_xticklabels(["RR-rule", "CNN", "CNN-GRU", "hyster.", "BEAT-AF"], fontsize=6.2)
    a.set_ylabel("false ep./24 h", fontsize=7.0, labelpad=1)
    for i, v in enumerate(vals):
        a.text(i, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color=INK)

    # ================================================================ EVALUATE
    band(ax, 0.014, 0.240, "eval", "EVALUATE")
    box(ax, 0.086, 0.060, 0.164, 0.162, "eval", "subject-disjoint CV")
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((0.108 + c * 0.023, 0.176 - r * 0.023), 0.017, 0.017,
                                   fc=C["eval"] if r == c else "white", ec=C["eval"], lw=0.9, zorder=3))
    ax.text(0.168, 0.070, f"{cfg['cv']['outer_folds']} outer folds, inner tuning", ha="center",
            fontsize=6.0, color=MUTED, zorder=4)

    arrow(ax, 0.258, 0.294, 0.140, "eval")

    box(ax, 0.302, 0.060, 0.216, 0.162, "eval", "locked evaluation", fill=True)
    for k, tx in enumerate(["thresholds and decoder frozen", "external AFDB, zero-shot",
                            "NSRDB stress test, no AF", "record-level bootstrap, 2000",
                            "Holm-corrected comparisons"]):
        ax.text(0.314, 0.180 - k * 0.024, "- " + tx, fontsize=6.8, color=INK, va="center", zorder=4)

    arrow(ax, 0.526, 0.562, 0.140, "eval")

    box(ax, 0.570, 0.054, 0.414, 0.168, "eval", "held-out results")
    ax.text(0.584, 0.186, "metric", fontsize=7.6, va="center", color=INK, zorder=4)
    ax.text(0.876, 0.186, "CNN-GRU", fontsize=7.6, va="center", ha="right", color=MUTED, zorder=4)
    ax.text(0.972, 0.186, "BEAT-AF", fontsize=7.6, va="center", ha="right", color=C["eval"], zorder=4)
    ax.plot([0.580, 0.974], [0.177] * 2, lw=1.0, color=C["eval"], zorder=4)
    rows = [("window AUROC", "window_auroc", "{:.3f}"), ("false episodes / 24 h", "fe24", "{:.1f}"),
            ("fragmentation index", "fragmentation", "{:.2f}"), ("burden MAE (pp)", "burden_mae_pp", "{:.2f}")]
    for k, (lab, col, fmt) in enumerate(rows):
        y = 0.163 - k * 0.022
        ax.text(0.584, y, lab, fontsize=7.4, va="center", color=INK, zorder=4)
        ax.text(0.876, y, fmt.format(num(t2.loc["CNN-GRU state", col])), fontsize=7.4, va="center",
                ha="right", color=MUTED, zorder=4)
        ax.text(0.972, y, fmt.format(num(t2.loc["BEAT-AF", col])), fontsize=7.4, va="center",
                ha="right", color=C["eval"], zorder=4)
    ax.plot([0.580, 0.974], [0.0855] * 2, lw=0.8, color=PALE, zorder=4)
    ax.text(0.584, 0.072, "NSRDB median false ep./day", fontsize=7.4, va="center", color=INK, zorder=4)
    ax.text(0.876, 0.072, f"{ns.loc['CNN-GRU state', 'median_fe24']:.2f}", fontsize=7.4,
            va="center", ha="right", color=MUTED, zorder=4)
    ax.text(0.972, 0.072, f"{ns.loc['BEAT-AF', 'median_fe24']:.2f}", fontsize=7.4, va="center",
            ha="right", color=C["eval"], zorder=4)

    ax.text(0.528, 0.030, "matched window discrimination, an order of magnitude fewer false episodes, "
                          "and stable episode structure on unseen databases",
            ha="center", fontsize=7.4, color=INK, zorder=3)

    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=500)
    return fig

