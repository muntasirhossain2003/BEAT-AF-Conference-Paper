"""Graphical methodology overview of the BEAT-AF pipeline, drawn from the real data and results.

Four bands, following the flow of the study: data and preprocessing (Sec. 4, 5.2), causal model
(Sec. 5.3-5.7), decoding and episode metrics (Sec. 5.9, 6), and the locked evaluation protocol (Sec. 5.10, 9).
Plot text follows the house style: Arial, bold, 14 pt inside the axes and 16 pt for axis titles.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

BAND = {"data": ("#1f77b4", "#e8f1fa"), "model": ("#2ca02c", "#e7f4e7"),
        "decode": ("#ff7f0e", "#fdeedd"), "eval": ("#00868b", "#e0f1f2")}
INK, MUTED = "#1b1b1b", "#4a5563"


def house_style(base=14, title=16):
    """House plot style: Arial, bold, 14 pt in the axes and 16 pt axis titles."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": base, "font.weight": "bold",
        "axes.labelsize": title, "axes.labelweight": "bold", "axes.titlesize": title, "axes.titleweight": "bold",
        "xtick.labelsize": base, "ytick.labelsize": base, "legend.fontsize": base,
        "axes.linewidth": 1.2, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
    })


def _band(ax, y0, h, key, label):
    col, tint = BAND[key]
    ax.add_patch(FancyBboxPatch((0.075, y0), 0.915, h, boxstyle="round,pad=0.004", fc=tint, ec=col, lw=1.2, zorder=0))
    ax.add_patch(FancyBboxPatch((0.008, y0), 0.060, h, boxstyle="round,pad=0.004", fc=col, ec=col, lw=1.2, zorder=1))
    ax.text(0.038, y0 + h / 2, label, ha="center", va="center", fontsize=7.4, color="white",
            fontweight="bold", rotation=90, zorder=2)
    return col


def _card(ax, x, y, w, h, title, col, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004", fc="white", ec=col, lw=1.0, zorder=2))
    if title:
        ax.text(x + w / 2, y + h + 0.008, title, ha="center", va="bottom", fontsize=fs, color=col, fontweight="bold",
                zorder=3)
    return x + w / 2, y + h / 2


def _flow(ax, x0, x1, y, col, lw=1.6):
    ax.annotate("", (x1, y), (x0, y), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.55", lw=lw, color=col,
                                shrinkA=0, shrinkB=0))


def _mini(ax, x, y, w, h):
    """An inset axes placed in figure-relative coordinates of the host axes."""
    return ax.inset_axes([x, y, w, h], transform=ax.transData)


def overview_figure(cfg, ecg_af, ecg_sr, rr_af, rr_sr, occupancy, tradeoff, ceiling, table2, out=None):
    """Build the methodology overview. All inputs come from the analysis, nothing is illustrative."""
    fig = plt.figure(figsize=(7.16, 8.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    # ---------------------------------------------------------------- band 1: data and preprocessing
    col = _band(ax, 0.762, 0.205, "data", "DATA")
    a = _mini(ax, 0.090, 0.800, 0.150, 0.130)
    for i, (sig, c, lab) in enumerate(((ecg_af, "#1f77b4", "AF"), (ecg_sr, "#7fb3d8", "sinus"))):
        s = (np.asarray(sig, float) - np.median(sig))
        s = s / (5 * np.std(s) + 1e-9)
        a.plot(np.arange(len(s)) / len(s), np.clip(s, -1, 1) - 2.1 * i, lw=0.5, color=c)
        a.text(1.0, -2.1 * i + 0.9, lab, fontsize=5.4, color=c, ha="right", fontweight="bold")
    a.set_axis_off()
    ax.text(0.165, 0.940, "LTAFDB 84 rec. | AFDB 23 | NSRDB 18", ha="center", fontsize=5.8, color=INK, fontweight="bold")
    ax.text(0.165, 0.786, "raw two-lead ECG", ha="center", fontsize=5.8, color=col, fontweight="bold")

    x, y, w, h = 0.285, 0.800, 0.150, 0.130
    _card(ax, x, y, w, h, "preprocessing", col)
    for k, t in enumerate(["resample 128 Hz", "causal 0.5-40 Hz", "validity + noise", "robust norm."]):
        ax.text(x + w / 2, y + h - 0.024 - k * 0.028, t, ha="center", fontsize=5.6, color=INK)
    _flow(ax, 0.245, 0.281, 0.865, col)

    x2 = 0.480
    _card(ax, x2, y, w, h, "causal windows", col)
    for i, dx in enumerate((0.0, 0.010, 0.020)):
        ax.add_patch(FancyBboxPatch((x2 + 0.020 + dx, y + 0.052 - dx * 0.6), 0.070, 0.048,
                                    boxstyle="round,pad=0.003", fc="white" if i < 2 else "#dbe9f6",
                                    ec=col, lw=0.6, zorder=3 + i))
    ax.text(x2 + w / 2, y + 0.030, f"L={cfg['windows']['L_s']} s, S={cfg['windows']['S_s']} s, K={cfg['windows']['K']}",
            ha="center", fontsize=5.6, color=INK)
    ax.text(x2 + w / 2, y + 0.122, "past only", ha="center", fontsize=5.4, color=col, fontweight="bold")
    _flow(ax, 0.440, 0.476, 0.865, col)

    x3 = 0.675
    _card(ax, x3, y, 0.300, h, "boundary-aware targets", col)
    b = _mini(ax, x3 + 0.020, y + 0.022, 0.260, 0.088)
    t_s, r, q_on, q_off = occupancy
    b.plot(t_s, r, color=INK, lw=1.0)
    b.plot(t_s, q_on, color="#b8860b", lw=0.9)
    b.plot(t_s, q_off, color="#2f6f9f", lw=0.9, ls="--")
    b.set(xticks=[], yticks=[], ylim=(-0.08, 1.15))
    for sp in b.spines.values():
        sp.set_visible(False)
    ax.text(x3 + 0.150, y + 0.006, "occupancy $r_t$ + one-sided onset/offset", ha="center", fontsize=5.4, color=MUTED)
    _flow(ax, 0.635, 0.671, 0.865, col)

    # ---------------------------------------------------------------- band 2: causal model
    col = _band(ax, 0.540, 0.198, "model", "MODEL")
    mc = cfg["model"]
    _card(ax, 0.090, 0.578, 0.185, 0.125, "residual CNN encoder", col)
    for k, t in enumerate([str(mc["encoder_widths"]).replace(" ", ""), "kernels " + str(mc["encoder_kernels"]).replace(" ", ""),
                           "GN + GELU + drop", "GAP -> $e_t$"]):
        ax.text(0.182, 0.678 - k * 0.026, t, ha="center", fontsize=5.6, color=INK)
    _flow(ax, 0.281, 0.317, 0.640, col)

    _card(ax, 0.322, 0.578, 0.175, 0.125, "unidirectional GRU", col)
    for k, cx in enumerate((0.372, 0.412, 0.452)):
        ax.add_patch(FancyBboxPatch((cx - 0.017, 0.630), 0.034, 0.040, boxstyle="round,pad=0.003",
                                    fc="#e7f4e7", ec=col, lw=0.7, zorder=3))
        ax.text(cx, 0.650, ["$h_{t-2S}$", "$h_{t-S}$", "$h_t$"][k], ha="center", va="center", fontsize=4.8, zorder=4)
        if k:
            ax.plot([cx - 0.023, cx - 0.019], [0.650, 0.650], lw=0.8, color=col, zorder=4)
            ax.plot([cx - 0.019], [0.650], marker=(3, 0, -90), ms=2.0, color=col, zorder=4)
    ax.text(0.410, 0.600, f"hidden {mc['gru_hidden']}, no future windows", ha="center", fontsize=5.4, color=col)
    _flow(ax, 0.503, 0.539, 0.640, col)

    _card(ax, 0.544, 0.578, 0.150, 0.125, "three heads", col)
    for k, t in enumerate(["state $p_t$", "onset $p^{on}_t$", "offset $p^{off}_t$"]):
        ax.add_patch(FancyBboxPatch((0.560, 0.676 - k * 0.036), 0.118, 0.028, boxstyle="round,pad=0.003",
                                    fc="#e7f4e7", ec=col, lw=0.7, zorder=3))
        ax.text(0.619, 0.690 - k * 0.036, t, ha="center", va="center", fontsize=5.4, zorder=4)
    _flow(ax, 0.700, 0.736, 0.640, col)

    lc = cfg["loss"]
    _card(ax, 0.741, 0.578, 0.234, 0.125, "joint objective (Eq. 23)", col)
    for k, (sym, lam) in enumerate([("$L_{state}$ soft occupancy", "1"), ("$L_{tr}$ focal transition", f"{lc['lambda_tr']:g}"),
                                    ("$L_{burden}$ chunk burden", f"{lc['lambda_B']:g}"),
                                    ("$L_{topo}$ total variation", f"{lc['lambda_T']:g}"),
                                    ("$L_{smooth}$ stable region", f"{lc['lambda_S']:g}")]):
        ax.text(0.752, 0.682 - k * 0.023, sym, fontsize=5.2, color=INK, va="center")
        ax.text(0.966, 0.682 - k * 0.023, rf"$\lambda$={lam}", fontsize=5.2, color=col, va="center", ha="right")

    # ---------------------------------------------------------------- band 3: decoding and metrics
    col = _band(ax, 0.318, 0.198, "decode", "DECODE")
    _card(ax, 0.090, 0.356, 0.215, 0.125, "causal state decoder", col)
    cx = (0.135, 0.197, 0.259)
    for c, lab, fc, w in zip(cx, ("non-AF", "U", "AF"), ("white", "#f4f4f4", "#fdeedd"), (0.062, 0.030, 0.040)):
        ax.add_patch(Ellipse((c, 0.432), w, 0.040, fc=fc, ec=col, lw=0.9, zorder=3))
        ax.text(c, 0.432, lab, ha="center", va="center", fontsize=4.8, zorder=4)
    for x0, x1 in ((cx[0] + 0.033, cx[1] - 0.017), (cx[1] + 0.017, cx[2] - 0.022)):
        ax.plot([x0, x1], [0.432, 0.432], lw=0.9, color=col, zorder=4)
        ax.plot([x1], [0.432], marker=(3, 0, -90), ms=2.2, color=col, zorder=4)
    ax.plot([cx[2], cx[2], cx[0]], [0.410, 0.392, 0.392], lw=0.9, color=col, zorder=3)
    ax.plot([cx[0]], [0.409], marker=(3, 0, 0), ms=2.2, color=col, zorder=4)
    ax.text(0.197, 0.470, r"$s_t=\alpha s_{t-S}+(1-\alpha)\,\mathrm{logit}\,p^{cal}_t$", ha="center", fontsize=5.2)
    ax.text(0.197, 0.372, "confirm after $K_{on}$ / $K_{off}$ decisions", ha="center", fontsize=5.2, color=MUTED)
    _flow(ax, 0.311, 0.347, 0.418, col)

    _card(ax, 0.352, 0.356, 0.180, 0.125, "episode metrics", col)
    for k, t in enumerate(["one-to-one IoU match", "false episodes / 24 h", "fragmentation, merging",
                           "onset / offset delay", "record-level burden"]):
        ax.text(0.442, 0.462 - k * 0.023, t, ha="center", fontsize=5.2, color=INK)
    _flow(ax, 0.538, 0.574, 0.418, col)

    c1 = _mini(ax, 0.594, 0.372, 0.170, 0.092)
    for nm, d, cc, mk in tradeoff:
        c1.plot(d["episode_sensitivity"], d["fe24"], marker=mk, ms=2.2, lw=1.0, color=cc, label=nm)
    c1.set_yscale("log")
    c1.set_xlabel("episode sens.", fontsize=5.4, fontweight="bold", labelpad=1)
    c1.set_ylabel("false ep./24 h", fontsize=5.4, fontweight="bold", labelpad=1)
    c1.tick_params(labelsize=4.8, length=2, pad=1)
    c1.legend(frameon=False, fontsize=4.6, loc="upper left", handlelength=1.0, borderaxespad=0.1)
    ax.text(0.679, 0.484, "alarm-sensitivity trade-off", ha="center", fontsize=6.4, color=col, fontweight="bold")

    c2 = _mini(ax, 0.820, 0.372, 0.150, 0.092)
    pos = np.arange(len(ceiling["L_s"]))
    c2.bar(pos, ceiling["sens_long"], color="#9bb7d4", edgecolor="#1f77b4", lw=0.8, label="ceiling")
    c2.plot(pos, ceiling["achieved"], "o-", color=col, lw=1.2, ms=3, label="achieved")
    c2.set_xticks(pos)
    c2.set_xticklabels([str(int(v)) for v in ceiling["L_s"]])
    c2.legend(frameon=False, fontsize=4.6, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    c2.set_xlabel("window L (s)", fontsize=5.4, fontweight="bold", labelpad=1)
    c2.set_ylabel("episode sens.", fontsize=5.4, fontweight="bold", labelpad=1)
    c2.tick_params(labelsize=4.8, length=2, pad=1)
    ax.text(0.895, 0.484, "attainable ceiling", ha="center", fontsize=6.4, color=col, fontweight="bold")

    # ---------------------------------------------------------------- band 4: locked evaluation
    col = _band(ax, 0.055, 0.238, "eval", "EVALUATE")
    _card(ax, 0.090, 0.093, 0.215, 0.165, "nested subject-disjoint CV", col)
    for f in range(5):
        for k in range(5):
            ax.add_patch(plt.Rectangle((0.104 + k * 0.037, 0.210 - f * 0.024), 0.033, 0.018,
                                       fc=("#00868b" if k == f else "#cfe4e6"), ec="white", lw=0.6, zorder=3))
    ax.text(0.197, 0.078, "5 outer folds x 13 variants x 3 seeds", ha="center", fontsize=5.2, color=MUTED)
    _flow(ax, 0.311, 0.347, 0.175, col)

    _card(ax, 0.352, 0.093, 0.180, 0.165, "locked external test", col)
    for k, t in enumerate(["configuration locked", "retrain on all LTAFDB", "AFDB: zero-shot",
                           "NSRDB: false-alarm", "evaluated exactly once"]):
        ax.text(0.442, 0.230 - k * 0.026, t, ha="center", fontsize=5.2, color=INK)
    _flow(ax, 0.538, 0.574, 0.175, col)

    _card(ax, 0.579, 0.093, 0.396, 0.165, "headline outcome", col)
    rows = [("", "CNN-GRU", "BEAT-AF")] + table2
    for i, (lab, a_, b_) in enumerate(rows):
        yy = 0.236 - i * 0.026
        bold = i == 0
        ax.text(0.592, yy, lab, fontsize=5.4, color=INK, va="center", fontweight="bold" if bold else "normal")
        ax.text(0.845, yy, a_, fontsize=5.4, color=MUTED, va="center", ha="center",
                fontweight="bold" if bold else "normal")
        ax.text(0.945, yy, b_, fontsize=5.4, color=col, va="center", ha="center", fontweight="bold")

    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=400)
    return fig
