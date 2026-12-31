"""Required figures (Sec. 7.2) and the label-alignment sanity check (Sec. 8.2 step 1)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

from src.metrics import evaluation as E

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})


def label_alignment_check(store, n=20, seed=0, out=None):
    """Plot ECG around randomly selected annotated onsets and offsets to confirm label alignment visually."""
    from src.audit import annotations as ann
    rng = np.random.default_rng(seed)
    events = []
    for r in store.records:
        ons, offs = ann.boundary_times(store.meta[r]["intervals"], store.sig[r].shape[-1] / store.fs)
        events += [(r, t, "onset") for t in ons] + [(r, t, "offset") for t in offs]
    pick = [events[i] for i in rng.choice(len(events), min(n, len(events)), replace=False)]
    fig, axes = plt.subplots(len(pick), 1, figsize=(7, 1.0 * len(pick)), squeeze=False)
    for ax, (r, t, kind) in zip(axes[:, 0], pick):
        a, b = int((t - 10) * store.fs), int((t + 10) * store.fs)
        a = max(a, 0)
        x = np.asarray(store.sig[r][0, a:b], float)
        tt = np.arange(a, a + len(x)) / store.fs - t
        ax.plot(tt, x, lw=0.5, color="k")
        y = store.meta[r]["y"][a:a + len(x)]
        ax.fill_between(tt, x.min(), x.max(), where=y == 1, color="tab:red", alpha=0.15, lw=0)
        ax.axvline(0, color="tab:blue", lw=0.8)
        ax.set_ylabel(f"{r}\n{kind}", rotation=0, ha="right", fontsize=6)
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("time relative to annotated boundary (s)")
    fig.tight_layout()
    if out:
        fig.savefig(out)
    return fig


INK, EDGE, FILL, ACCENT, AF_C = "#1b1b1b", "#31537a", "#eaf0f8", "#b8860b", "#8c6d1f"
MUTED = "#5a6470"

# one basic colour per stage: blue input, green encoder, orange temporal, purple heads, red decoder
STAGE = {"input": ("#1f77b4", "#dce9f5"), "encoder": ("#2ca02c", "#dff0df"), "temporal": ("#ff7f0e", "#ffeada"),
         "heads": ("#9467bd", "#ece4f5"), "decoder": ("#00868b", "#d9eef0"), "loss": ("#8c564b", "#f2e8e5")}


def _box(ax, x, y, w, h, text, fc=FILL, ec=EDGE, fs=6.2, style="round,pad=0.004", lw=0.7, ls="-", zorder=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=zorder + 1, color=INK,
            linespacing=1.35)
    return x + w, y + h / 2


def _arrow(ax, xy_from, xy_to, ls="-", lw=0.7, color=EDGE, rad=0.0, shrink=1.5, zorder=4, head=None):
    hw, hl = head or (0.085 + 0.065 * lw, 0.34 + 0.24 * lw)
    ax.annotate("", xy_to, xy_from, zorder=zorder,
                arrowprops=dict(arrowstyle=f"-|>,head_width={hw},head_length={hl}", lw=lw, color=color,
                                linestyle=ls, shrinkA=shrink, shrinkB=shrink, joinstyle="miter",
                                capstyle="butt", connectionstyle=f"arc3,rad={rad}"))


def _link(ax, x0, y0, x1, y1, color, lw=0.8, ms=2.0, zorder=4):
    """Short connector: a line ending in a small marker, for gaps too narrow for a scaled arrow head."""
    ax.plot([x0, x1], [y0, y1], lw=lw, color=color, zorder=zorder, solid_capstyle="butt")
    ax.plot([x1], [y1], marker=(3, 0, -90 if x1 > x0 else (90 if x1 < x0 else (0 if y1 > y0 else 180))),
            ms=ms, color=color, mec=color, zorder=zorder)


def _dash_arrow(ax, xy_from, xy_to, color, lw=1.0, ls=(0, (3, 2)), rad=0.0, zorder=4):
    """Dashed/dotted connector with a solid head: a dashed arrow style breaks the head into fragments,
    so the shaft is drawn as a dashed curve and only the tip as a solid arrow."""
    p0, p1 = np.asarray(xy_from, float), np.asarray(xy_to, float)
    d = p1 - p0
    ctrl = (p0 + p1) / 2 + rad * np.array([-d[1], d[0]])
    t = np.linspace(0, 1, 160)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1
    ax.plot(pts[:-6, 0], pts[:-6, 1], lw=lw, ls=ls, color=color, zorder=zorder, solid_capstyle="butt")
    _arrow(ax, pts[-10], pts[-1], lw=lw, color=color, shrink=0, zorder=zorder)


def _panel_a(ax, cfg, snippet=None):
    """Causal window sequence -> encoder (+ optional RR branch) -> unidirectional GRU -> three heads,
    joint losses and the causal state decoder (Sec. 5.3-5.9), drawn as a flow graph: compact nodes,
    arrows in open space, one basic colour per stage."""
    mc, wc, lc, sc, dc = cfg["model"], cfg["windows"], cfg["loss"], cfg["signal"], cfg["decoder"]
    n_samp = int(wc["L_s"] * sc["target_fs"])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    W, E, G, H, D = (0.015, 0.150), (0.198, 0.340), (0.388, 0.530), (0.578, 0.712), (0.762, 0.995)
    PATH_Y, SHAPE_Y, HEAD_Y = 0.760, 0.586, 0.880

    for (x0, x1), label, key in ((W, "input", "input"), (E, "encoder", "encoder"),
                                 (G, "temporal", "temporal"), (H, "heads", "heads"),
                                 (D, "decoder", "decoder")):
        ax.text((x0 + x1) / 2, HEAD_Y, label, ha="center", fontsize=5.4, color=STAGE[key][0], fontweight="bold")

    # --- input: stack of causal windows ending at the decision time t
    col, tint = STAGE["input"]
    for i, dx in enumerate((0.000, 0.010, 0.020)):
        ax.add_patch(FancyBboxPatch((W[0] + dx, 0.700 - dx * 0.9), W[1] - W[0] - 0.020, 0.128,
                                    boxstyle="round,pad=0.004", fc="white" if i < 2 else "#eef5fc",
                                    ec=col, lw=0.7, zorder=2 + i))
    if snippet is not None:
        x = np.asarray(snippet, float)
        x = (x - np.median(x)) / (5 * (np.std(x) + 1e-6))
        tt = np.linspace(W[0] + 0.028, W[1] - 0.004, len(x))
        for j, (off, c) in enumerate(((0.770, col), (0.726, "#7fb3d8"))):
            ax.plot(tt, off + 0.024 * np.clip(np.roll(x, j * len(x) // 3), -1, 1), lw=0.35, color=c, zorder=6)
    ax.text(W[0], 0.845, f"$K$={wc['K']} windows, $L$={wc['L_s']} s, $S$={wc['S_s']} s", ha="left",
            fontsize=4.8, color="#4a5563")
    ax.annotate("", (W[1] - 0.010, 0.662), (W[0], 0.662),
                arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.26", lw=0.7, color=col))
    ax.text(W[0], 0.634, "past only, up to $t$", ha="left", va="center", fontsize=4.6, color=col)

    # --- encoder and optional RR branch (Eq. 11)
    col, tint = STAGE["encoder"]
    _box(ax, E[0], 0.700, E[1] - E[0], 0.128, "residual CNN encoder\n" + str(mc["encoder_widths"]).replace(" ", "") +
         "\nGAP $\\rightarrow\\ \\mathbf{e}_t$", fs=5.1, fc="white", ec=col, lw=1.0)
    _box(ax, E[0], 0.482, E[1] - E[0], 0.092, "RR branch (optional)\n$g_\\phi(\\mathbf{u}_t)$",
         fs=4.9, fc="white", ec=col, lw=0.8, ls="--")
    _arrow(ax, (W[1] + 0.004, PATH_Y), (E[0] - 0.005, PATH_Y), lw=1.3, color=col, shrink=0.4)
    _dash_arrow(ax, (W[1] + 0.006, 0.688), (E[0] + 0.030, 0.580), col, lw=1.0, rad=-0.22)

    # --- temporal: unidirectional GRU (Eq. 12)
    col, tint = STAGE["temporal"]
    _box(ax, G[0], 0.672, G[1] - G[0], 0.168, "", fc="white", ec=col, lw=1.0, zorder=1)
    ax.text(np.mean(G), 0.812, "unidirectional GRU", ha="center", fontsize=5.2, color=col, fontweight="bold")
    ax.text(G[0] + 0.016, 0.756, r"$\cdots$", ha="center", va="center", fontsize=5.2, color=col)
    cells = [(0.446, "$h_{t-S}$"), (0.506, "$h_t$")]
    for k, (cx_, lab) in enumerate(cells):
        ax.add_patch(FancyBboxPatch((cx_ - 0.022, 0.734), 0.044, 0.044, boxstyle="round,pad=0.003",
                                    fc=tint, ec=col, lw=0.7, zorder=3))
        ax.text(cx_, 0.756, lab, ha="center", va="center", fontsize=4.8, zorder=4)
    # short connectors drawn as line + marker so no head can spill into a cell
    for x_from, x_to in ((G[0] + 0.024, cells[0][0] - 0.026), (cells[0][0] + 0.025, cells[1][0] - 0.026)):
        _link(ax, x_from, 0.756, x_to, 0.756, col, lw=0.9, ms=2.2)
    ax.text(np.mean(G), 0.699, f"hidden {mc['gru_hidden']}, no future windows", ha="center", fontsize=4.6, color=col)
    _arrow(ax, (E[1] + 0.008, PATH_Y), (G[0] - 0.005, PATH_Y), lw=1.3, color=col, shrink=0.4)
    _dash_arrow(ax, (E[1] + 0.006, 0.540), (G[0] + 0.020, 0.666), col, lw=1.0, rad=0.22)

    # --- heads (Eqs. 13-15)
    col, tint = STAGE["heads"]
    for text, y in (("state $p_t$", 0.832), ("onset $p^{on}_t$", 0.756), ("offset $p^{off}_t$", 0.680)):
        _box(ax, H[0], y - 0.026, H[1] - H[0], 0.052, text, fs=5.1, fc=tint, ec=col, lw=0.9)
        _arrow(ax, (G[1] + 0.008, PATH_Y), (H[0] - 0.005, y), lw=1.0, color=col, shrink=0.4,
               rad=0.05 if y > PATH_Y else -0.05)

    # --- decoder (Eqs. 25-27)
    col, tint = STAGE["decoder"]
    _box(ax, D[0], 0.596, D[1] - D[0] - 0.004, 0.248, "", fc="white", ec=col, lw=1.0, zorder=1)
    ax.text(np.mean(D) - 0.002, 0.826, "causal state decoder", ha="center", fontsize=5.2, color=col, fontweight="bold")
    ax.text(np.mean(D) - 0.002, 0.793, r"$s_t=\alpha s_{t-S}+(1\!-\!\alpha)\,\mathrm{logit}\,p^{cal}_t$",
            ha="center", fontsize=4.6, color=INK)
    cx = (D[0] + 0.046, np.mean(D), D[1] - 0.046)
    for c, lab, fc, w in zip(cx, ("non-AF", "U", "AF"), ("white", "#f4f4f4", tint), (0.058, 0.028, 0.036)):
        ax.add_patch(Ellipse((c, 0.724), w, 0.044, fc=fc, ec=col, lw=0.8, zorder=3))
        ax.text(c, 0.724, lab, ha="center", va="center", fontsize=4.5, zorder=4, color=INK)
    _link(ax, cx[0] + 0.031, 0.724, cx[1] - 0.017, 0.724, col, lw=0.9, ms=2.2)
    _link(ax, cx[1] + 0.016, 0.724, cx[2] - 0.021, 0.724, col, lw=0.9, ms=2.2)
    ax.text(np.mean(cx[:2]), 0.757, r"$g^{on}\!\geq\!\theta_{on}$", ha="center", fontsize=4.3, color=col)
    ax.plot([cx[2], cx[2], cx[0]], [0.701, 0.676, 0.676], lw=0.9, color=col, zorder=2, solid_capstyle="round")
    _link(ax, cx[0], 0.676, cx[0], 0.6935, col, lw=0.9, ms=2.2)
    ax.text(np.mean(cx), 0.653, r"$g^{off}\!\geq\!\theta_{off}$, then $D_{min}$ / $G_{merge}$",
            ha="center", fontsize=4.3, color=col)
    ax.text(np.mean(D) - 0.002, 0.622, "episodes, onset/offset, burden", ha="center", fontsize=5.0,
            color=col, fontweight="bold")
    _arrow(ax, (H[1] + 0.008, PATH_Y), (D[0] - 0.005, PATH_Y), lw=1.3, color=col, shrink=0.4)

    for (x0, x1), txt, ha in ((W, f"$(K,2,{n_samp})$", "left"),
                              (E, f"$(K,{mc['encoder_widths'][-1]})$", "right"),
                              (G, f"$(K,{mc['gru_hidden']})$", "left"), (H, r"$3\times(K,)$", "left")):
        ax.text(x1 if ha == "right" else x0, SHAPE_Y, txt, ha=ha, fontsize=4.3, color="#5b6670")

    # --- expanded residual block
    col, tint = STAGE["encoder"]
    _box(ax, 0.015, 0.095, 0.455, 0.250, "", fc="white", ec=col, lw=0.8, zorder=0)
    ax.text(0.030, 0.308, "residual CNN encoder", fontsize=5.6, color=col, fontweight="bold")
    ax.text(0.030, 0.276, f"one residual block, repeated 4 times: widths {mc['encoder_widths']}, "
                          f"kernels {mc['encoder_kernels']}", fontsize=4.3, color="#4a5563")
    labels = ["conv $k$", "GN", "GELU", f"drop {mc['dropout']:g}", "conv $k$", "GN"]
    lefts, bw = np.linspace(0.046, 0.344, 6), 0.044
    for lab, x0 in zip(labels, lefts):
        ax.add_patch(FancyBboxPatch((x0, 0.188), bw, 0.048, boxstyle="round,pad=0.003", fc=tint, ec=col, lw=0.7, zorder=2))
        ax.text(x0 + bw / 2, 0.212, lab, ha="center", va="center", fontsize=4.2, zorder=3, color=INK)
    for x0, x1 in zip(lefts[:-1] + bw, lefts[1:]):
        _link(ax, x0 + 0.004, 0.212, x1 - 0.008, 0.212, col)
    ax.add_patch(Ellipse((0.424, 0.212), 0.013, 0.030, fc="white", ec=col, lw=0.8, zorder=3))
    ax.text(0.424, 0.2125, "+", ha="center", va="center", fontsize=4.8, zorder=4, color=col)
    _link(ax, lefts[-1] + bw + 0.004, 0.212, 0.4135, 0.212, col)
    _link(ax, 0.030, 0.212, lefts[0] - 0.008, 0.212, col)
    ax.plot([0.032, 0.032, 0.424], [0.209, 0.138, 0.138], lw=0.8, color=col, zorder=3, solid_capstyle="round")
    _link(ax, 0.424, 0.138, 0.424, 0.1935, col)
    ax.text(0.228, 0.114, "skip (1$\\times$1 conv when the shape changes)", fontsize=4.2, ha="center", color="#4a5563")

    # --- joint objective
    col, tint = STAGE["loss"]
    _box(ax, 0.505, 0.095, 0.490, 0.250, "", fc="white", ec=col, lw=0.8, zorder=0)
    ax.text(0.522, 0.308, "joint objective", fontsize=5.6, color=col, fontweight="bold")
    terms = [(r"$\mathcal{L}_{state}$", "soft occupancy BCE", "1", STAGE["heads"][0]),
             (r"$\mathcal{L}_{tr}$", "focal onset/offset", f"{lc['lambda_tr']:g}", STAGE["heads"][0]),
             (r"$\mathcal{L}_{burden}$", "chunk burden Huber", f"{lc['lambda_B']:g}", STAGE["temporal"][0]),
             (r"$\mathcal{L}_{topo}$", "total-variation count", f"{lc['lambda_T']:g}", STAGE["temporal"][0]),
             (r"$\mathcal{L}_{smooth}$", "stable-region penalty", f"{lc['lambda_S']:g}", STAGE["temporal"][0])]
    for i, (sym, desc, lam, c) in enumerate(terms):
        y = 0.260 - i * 0.036
        ax.text(0.524, y, sym, fontsize=4.9, va="center", color=c)
        ax.text(0.588, y, desc, fontsize=4.3, va="center", color="#4a5563")
        ax.text(0.985, y, rf"$\lambda={lam}$", fontsize=4.3, va="center", ha="right", color=col)
    _dash_arrow(ax, (H[1] - 0.022, 0.649), (0.700, 0.352), col, lw=0.9, ls=(0, (1.6, 1.6)), rad=-0.12)

    ax.text(0.0, 1.0, "BEAT-AF framework", fontsize=7.4, fontweight="bold", color=INK, va="top")
    ax.text(0.999, 0.998, "solid: causal path     dashed: optional     dotted: supervision",
            fontsize=4.4, ha="right", va="top", color="#5b6670")


def _targets_axes(fig, gs, cfg, t_s, r, q_on, q_off, onset_s, offset_s, rr_t=None, rr_d=None):
    """Three stacked rows: reference ECG with the annotated episode, the soft occupancy target with the
    Eq. (7) class bands, and the one-sided onset/offset targets of Eqs. (8)-(9)."""
    tc = cfg["targets"]
    b_min = (offset_s - onset_s) / 60
    tmin = (t_s - onset_s) / 60
    ax0, ax1, ax2 = (fig.add_subplot(gs[i]) for i in range(3))

    # --- RR tachogram: the beat-to-beat irregularity of the annotated episode
    ax0.axvspan(0, b_min, color=AF_C, alpha=0.09, lw=0)
    if rr_t is not None:
        ax0.plot((rr_t - onset_s) / 60, rr_d, ".", ms=0.9, color=INK, mew=0)
        ax0.set_ylim(np.percentile(rr_d, 1) - 0.08, np.percentile(rr_d, 99) + 0.08)
    ax0.tick_params(labelsize=5.2)
    ax0.set_ylabel("RR interval\n(s)", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=2)

    # --- soft occupancy target with the stable / transition bands
    ax1.axvspan(0, b_min, color=AF_C, alpha=0.09, lw=0)
    ax1.axhspan(tc["stable_high"], 1.05, color="#e8eef6", lw=0)
    ax1.axhspan(-0.05, tc["stable_low"], color="#e8eef6", lw=0)
    ax1.plot(tmin, r, color=INK, lw=1.1)
    # the non-AF label sits on the left, where the curve is flat, so the falling edge cannot cross it
    for y, lab, va, x, ha in ((tc["stable_high"], "stable AF", "bottom", 0.985, "right"),
                              (tc["stable_low"], "stable non-AF", "top", 0.015, "left")):
        ax1.axhline(y, color="#8b95a1", lw=0.5, ls=":")
        ax1.text(x, y, lab, fontsize=4.7, va=va, ha=ha, color="#4a5563", transform=ax1.get_yaxis_transform())
    ax1.text(0.02, 0.50, "transition", fontsize=4.7, color="#4a5563", transform=ax1.transAxes)
    ax1.set(ylim=(-0.05, 1.05), yticks=[0, 0.5, 1])
    ax1.set_ylabel("occupancy\n$r_t$  (Eq. 1)", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=2)

    # --- one-sided transition targets
    ax2.axvspan(0, b_min, color=AF_C, alpha=0.09, lw=0)
    ax2.plot(tmin, q_on, color=ACCENT, lw=1.0, label=r"$q^{on}_t$  (Eq. 2)")
    ax2.plot(tmin, q_off, color="#2f6f9f", lw=1.0, ls="--", label=r"$q^{off}_t$")
    d = tc["delta_b_s"] / 60
    ax2.annotate("", (0, 0.52), (d, 0.52), arrowprops=dict(arrowstyle="<->,head_width=0.09", lw=0.6, color=ACCENT))
    ax2.text(d * 1.15, 0.52, rf"$\Delta_b$={tc['delta_b_s']:g} s, $\sigma_b$={tc['sigma_b_s']:g} s",
             fontsize=5.0, va="center", color=ACCENT)
    ax2.annotate("zero before\nthe boundary", (-0.24, 0.05), (-1.45, 0.42), fontsize=4.9, color="#4a5563",
                 arrowprops=dict(arrowstyle="-|>,head_width=0.09,head_length=0.22", lw=0.5, color="#8b95a1"))
    ax2.set(ylim=(-0.05, 1.30), yticks=[0, 0.5, 1])
    ax2.set_ylabel("transition\ntargets", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=2)
    ax2.set_xlabel("time relative to annotated onset $a_j$ (min)", fontsize=6.2)
    ax2.legend(frameon=False, fontsize=5.2, loc="upper right", handlelength=1.3, borderaxespad=0.15, labelspacing=0.2)

    for ax in (ax0, ax1, ax2):
        ax.set_xlim(tmin[0], tmin[-1])
        ax.tick_params(labelsize=5.6)
        for x in (0.0, b_min):
            ax.axvline(x, color=AF_C, lw=0.6, ls=":")
    for ax in (ax0, ax1):
        ax.set_xticklabels([])
    ax0.text(0.0, 1.32, "boundary-aware targets", fontsize=7.4, fontweight="bold", color=INK,
             transform=ax0.transAxes, va="bottom")
    ax0.text(b_min / 2, 1.05, "annotated AF episode", fontsize=5.4, ha="center", va="bottom",
             color=AF_C, transform=ax0.get_xaxis_transform())
    for x, lab, ha in ((0.0, "$a_j$", "right"), (b_min, "$b_j$", "left")):
        ax0.text(x, 1.05, f" {lab} ", fontsize=6.0, ha=ha, va="bottom", color=AF_C,
                 transform=ax0.get_xaxis_transform())


def _panel_b(ax, cfg, t_s, r, q_on, q_off, onset_s, offset_s):
    """Soft occupancy target and the one-sided onset/offset targets around an annotated episode (Eqs. 6, 8, 9)."""
    tc = cfg["targets"]
    tmin = (t_s - onset_s) / 60
    b_min = (offset_s - onset_s) / 60
    ax.axvspan(0, b_min, color=AF_C, alpha=0.07, lw=0)
    ax.plot(tmin, r, color=INK, lw=1.0, label=r"occupancy $r_t$  (Eq. 6)")
    ax.plot(tmin, q_on, color=ACCENT, lw=0.9, label=r"onset $q^{on}_t$  (Eq. 8)")
    ax.plot(tmin, q_off, color="#2f6f9f", lw=0.9, ls="--", label=r"offset $q^{off}_t$  (Eq. 9)")
    for x, lab, ha in ((0.0, "$a_j$", "right"), (b_min, "$b_j$", "left")):
        ax.axvline(x, color=AF_C, lw=0.6, ls=":")
        ax.text(x + (0.02 if ha == "left" else -0.02), 1.03, lab, fontsize=6.0, ha=ha, color=AF_C)
    ax.text(b_min / 2, 1.03, "annotated AF episode", fontsize=5.6, ha="center", color=AF_C)
    d = tc["delta_b_s"] / 60
    ax.annotate("", (0, 0.62), (d, 0.62), arrowprops=dict(arrowstyle="<->,head_width=0.10", lw=0.6, color=ACCENT))
    ax.text(d * 1.1, 0.62, rf"$\Delta_b$={tc['delta_b_s']:g} s, $\sigma_b$={tc['sigma_b_s']:g} s",
            fontsize=5.4, va="center", color=ACCENT)
    ax.set(ylim=(-0.06, 1.17), xlabel="time relative to annotated onset (min)", ylabel="target value")
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_size(6.4)
    ax.yaxis.label.set_size(6.4)
    ax.legend(frameon=False, fontsize=5.4, loc="center right", handlelength=1.3, borderaxespad=0.1,
              labelspacing=0.25)
    ax.set_title("boundary-aware targets", fontsize=7.4, fontweight="bold", loc="left", color=INK, pad=3)


def _save(fig, out):
    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=400)
    return fig


def figure1a(cfg, snippet=None, out=None):
    """Fig. 1a (Sec. 7.2): the causal framework, drawn as its own figure."""
    fig = plt.figure(figsize=(7.16, 3.05))
    ax = fig.add_axes([0.008, 0.005, 0.984, 0.99])
    _panel_a(ax, cfg, snippet)
    return _save(fig, out)


def figure1b(cfg, index, rr_t=None, rr_d=None, onset_s=None, offset_s=None, out=None):
    """Fig. 1b (Sec. 7.2): reference rhythm, soft occupancy and one-sided transition targets, as its own figure."""
    fig = plt.figure(figsize=(3.6, 3.35))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.0, 1.0], hspace=0.18,
                          left=0.235, right=0.98, top=0.885, bottom=0.115)
    onset_s = index.t_s.iloc[0] if onset_s is None else onset_s
    offset_s = index.t_s.iloc[-1] if offset_s is None else offset_s
    _targets_axes(fig, gs, cfg, index.t_s.to_numpy(), index.r.to_numpy(), index.q_on.to_numpy(),
                  index.q_off.to_numpy(), onset_s, offset_s, rr_t, rr_d)
    return _save(fig, out)


def figure1(cfg, index, snippet=None, rr_t=None, rr_d=None, onset_s=None, offset_s=None, out=None):
    """Sec. 7.2 Figure 1, written as two separate files: <stem>a_framework and <stem>b_targets."""
    stem = str(out).replace(".pdf", "") if out else None
    fa = figure1a(cfg, snippet, out=f"{stem}a_framework.pdf" if stem else None)
    fb = figure1b(cfg, index, rr_t, rr_d, onset_s, offset_s, out=f"{stem}b_targets.pdf" if stem else None)
    return fa, fb


def representative_record(per_base, per_prop, column="fe24_record"):
    """Reproducible choice for Fig. 2 (Sec. 7.2): the record with the median improvement in `column`."""
    a = per_base.set_index("record")[column]
    b = per_prop.set_index("record")[column].loc[a.index]
    imp = (a - b).dropna().sort_values()
    return imp.index[len(imp) // 2]


def figure2(record, s_base, s_prop, eps_base, eps_prop, tab, out=None, names=("CNN-GRU", "BEAT-AF")):
    """Fig. 2 (Sec. 7.2): reference rhythm, both probability streams with their decoded episodes, the
    cumulative burden estimate and its running error, for one full record."""
    c_base, c_prop = STAGE["temporal"][0], STAGE["decoder"][0]
    fig = plt.figure(figsize=(7.16, 3.35), facecolor="white")
    gs = fig.add_gridspec(5, 1, height_ratios=[0.30, 1.0, 1.0, 0.95, 0.55], hspace=0.42,
                          left=0.205, right=0.985, top=0.905, bottom=0.235)
    ax = [fig.add_subplot(gs[i]) for i in range(5)]
    for a in ax:
        a.set_facecolor("white")
        a.tick_params(labelsize=5.8)
    h = lambda t: np.asarray(t, float) / 3600

    # --- reference rhythm ribbon
    for r in tab.itertuples():
        col = {"afib": AF_C, "afl": "#c8a13a", "junctional": "#9a9a9a", "unknown": "#d9d9d9"}.get(r.rhythm)
        if col:
            ax[0].axvspan(h(r.start_s), h(r.end_s), color=col, lw=0)
    ax[0].set(yticks=[], ylim=(0, 1))
    ax[0].set_ylabel("reference AF", fontsize=6, rotation=0, ha="right", va="center")

    # --- probability streams with their decoded episodes as a band underneath
    for a, s, eps, nm, col in ((ax[1], s_base, eps_base, names[0], c_base), (ax[2], s_prop, eps_prop, names[1], c_prop)):
        s = s[s.record == record]
        a.plot(h(s.t_s), s.p_cal, lw=0.25, color=col, alpha=0.85)
        for x0, x1 in eps:
            a.add_patch(plt.Rectangle((h(x0), -0.30), h(x1) - h(x0), 0.19, color=col, lw=0, clip_on=False))
        a.set(ylim=(-0.34, 1.05), yticks=[0, 0.5, 1])
        a.set_ylabel(f"{nm}, $p_t$", fontsize=6, rotation=0, ha="right", va="center")
        a.text(-0.085, -0.215, "episodes", transform=a.get_yaxis_transform(), fontsize=5.2,
               color=col, va="center", ha="right")
        a.text(0.012, 0.44, f"{len(eps)} decoded episodes", transform=a.transAxes, fontsize=5.6, color=col,
               ha="left", va="center", fontweight="bold")

    # --- cumulative AF burden: reference as a wide grey band, each method as a thin line on top
    ref = s_prop[(s_prop.record == record) & s_prop.valid]
    t_ref = ref.t_s.to_numpy()
    cum_ref = 100 * np.cumsum(ref.r.to_numpy() >= 0.5) / np.arange(1, len(t_ref) + 1)
    ax[3].plot(h(t_ref), cum_ref, color="#b9c0c7", lw=2.6, solid_capstyle="round", label="reference", zorder=1)
    curves = {}
    for s, eps, nm, col, ls in ((s_base, eps_base, names[0], c_base, (0, (3, 1.6))),
                                (s_prop, eps_prop, names[1], c_prop, "-")):
        s = s[(s.record == record) & s.valid]
        t = s.t_s.to_numpy()
        on = np.zeros(len(t), bool)
        for x0, x1 in eps:
            on |= (t >= x0) & (t < x1)
        cum = 100 * np.cumsum(on) / np.arange(1, len(t) + 1)
        curves[nm] = (t, cum, col, ls)
        ax[3].plot(h(t), cum, color=col, lw=0.9, ls=ls, label=nm, zorder=2)
    ax[3].set_ylabel("cumulative\nburden (%)", fontsize=6, rotation=0, ha="right", va="center")
    ax[3].legend(frameon=False, fontsize=5.4, ncol=3, loc="lower left", borderaxespad=0.2, handlelength=1.8)

    # --- running burden error, in its own row so the three curves above stay readable
    span = 0.0
    for nm, (t, cum, col, ls) in curves.items():
        m = t > t[0] + 600                      # ignore the start-up transient of a running mean
        err = cum[m] - np.interp(t[m], t_ref, cum_ref)
        span = max(span, float(np.abs(err).max()))
        ax[4].plot(h(t[m]), err, color=col, lw=0.9, ls=ls, label=nm)
    ax[4].axhline(0, color="#b9c0c7", lw=1.4, label="reference")
    ax[4].set_ylim(-1.2 * span, 1.2 * span)
    ax[4].set_ylabel("burden\nerror (pp)", fontsize=6, rotation=0, ha="right", va="center")
    ax[4].legend(frameon=False, fontsize=5.2, ncol=3, loc="upper right", bbox_to_anchor=(1.0, -1.55),
                 borderaxespad=0.0, handlelength=1.8, columnspacing=1.2)
    ax[4].set_xlabel("time (h)", fontsize=6.5)

    for a in ax:                                # every row label on the same column
        a.yaxis.set_label_coords(-0.085, 0.5)
        a.set_xlim(0, h(max(s_prop[s_prop.record == record].t_s.max(), tab.end_s.max())))
    for a in ax[:4]:
        a.set_xticklabels([])
    ax[0].set_title(f"Record {record}", fontsize=7.4, fontweight="bold", loc="left", color=INK, pad=4)
    return _save(fig, out)


DUR_LABEL = {"frag_30_60": "30-60 s", "frag_60_300": "1-5 min", "frag_300_1800": "5-30 min",
             "frag_1800_inf": "> 30 min"}


MATCHED_COL = "#6a3d9a"


def figure3(tradeoff, per_by_method, out=None):
    """Fig. 3 (Sec. 7.2): (a) false episodes vs episode sensitivity across decoder thresholds;
    (b) burden Bland-Altman agreement; (c) fragmentation by episode-duration group."""
    names = list(per_by_method)
    c_base, c_prop = STAGE["temporal"][0], STAGE["decoder"][0]
    matched = "State loss only"   # CNN-GRU network with the same causal state decoder
    col = {n: (c_prop if "BEAT" in n else MATCHED_COL if n == matched else c_base) for n in set(names) | set(tradeoff)}
    short = lambda n: "BEAT-AF" if "BEAT" in n else "CNN-GRU + decoder" if n == matched else "CNN-GRU"
    mark = lambda n: "s" if "BEAT" in n else "^" if n == matched else "o"

    fig = plt.figure(figsize=(7.16, 2.9), facecolor="white")
    gs = fig.add_gridspec(1, 3, wspace=0.40, left=0.068, right=0.982, top=0.830, bottom=0.330)
    ax = [fig.add_subplot(gs[i]) for i in range(3)]
    titles = [("(a)  alarms vs sensitivity", "one marker per decoder threshold; lower is better"),
              ("(b)  burden agreement", "one marker per record; dashed: 95% LoA"),
              ("(c)  fragmentation by duration", "extra episodes per reference episode")]
    for a, (t, sub) in zip(ax, titles):
        a.set_facecolor("white")
        a.tick_params(labelsize=6.4)
        a.set_title(t, loc="left", fontsize=7.6, fontweight="bold", color=INK, pad=12)
        a.text(0.0, 1.025, sub, transform=a.transAxes, fontsize=5.9, color=MUTED, va="bottom")

    # --- (a) the alarm/sensitivity trade-off, log scale so both clusters are readable
    for name, df in tradeoff.items():
        ax[0].plot(df.episode_sensitivity, df.fe24, marker=mark(name), ms=2.6, lw=1.2,
                   color=col[name], label=short(name))
    ax[0].set_yscale("log")
    ax[0].set_xlabel("episode sensitivity", fontsize=7.4)
    ax[0].set_ylabel("false episodes / 24 h", fontsize=7.4)
    ax[0].legend(frameon=False, fontsize=6.6, handlelength=1.2, borderaxespad=0.0, loc="upper center",
                 bbox_to_anchor=(0.5, -0.26), ncol=1, labelspacing=0.35)

    # --- (b) burden agreement; the legend sits under the panel so no point is hidden by it
    handles = []
    for name in names:
        ba = E.bland_altman(per_by_method[name])
        ax[1].scatter(ba["mean"], ba["diff"], s=7, color=col[name], edgecolor="none", alpha=0.85,
                      label=f"{short(name)}, bias {ba['bias']:+.1f} pp")
        ax[1].axhline(ba["bias"], lw=0.8, color=col[name])
        for l in ba["loa"]:
            ax[1].axhline(l, lw=0.7, ls="--", color=col[name], alpha=0.8)
    ax[1].axhline(0, lw=0.6, color="#b9c0c7", zorder=0)
    ax[1].set_xlabel("mean burden (%)", fontsize=7.4)
    ax[1].set_ylabel("predicted - reference (pp)", fontsize=7.4)
    ba_p = E.bland_altman(per_by_method[[n for n in names if "BEAT" in n][0]])
    for y, tx in ((ba_p["loa"][1], "+1.96 SD"), (ba_p["bias"], "bias"), (ba_p["loa"][0], "-1.96 SD")):
        ax[1].text(0.995, y, tx, transform=ax[1].get_yaxis_transform(), fontsize=5.6, color=MUTED,
                   va="bottom", ha="right")
    ax[1].legend(frameon=False, fontsize=6.4, handlelength=0.9, borderaxespad=0.0, scatterpoints=1,
                 loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, labelspacing=0.35)

    # --- (c) fragmentation by reference episode duration
    pooled = {n: E.pooled_metrics(per_by_method[n]) for n in names}
    keys = [k for k in pooled[names[0]] if k.startswith("frag_") and k != "frag_record"]
    width = 0.8 / max(len(names), 1)
    for i, n in enumerate(names):
        v = [max(pooled[n][k], 1e-3) for k in keys]
        ax[2].bar(np.arange(len(keys)) + i * width, v, width, color=col[n], edgecolor=col[n], lw=0.8,
                  label=short(n))
        for x, y in zip(np.arange(len(keys)) + i * width, v):
            ax[2].text(x, y * 1.15, f"{y:.2f}", ha="center", va="bottom", fontsize=5.8 if len(names) < 3 else 4.6, color=INK)
    ax[2].set_yscale("log")
    ax[2].set_xticks(np.arange(len(keys)) + width * (len(names) - 1) / 2)
    ax[2].set_xticklabels([DUR_LABEL.get(k, k) for k in keys], fontsize=5.9)
    ax[2].set_xlabel("reference episode duration", fontsize=7.4)
    ax[2].set_ylabel("fragmentation index (log)", fontsize=7.4)
    ax[2].set_ylim(top=max(max(pooled[n][k] for k in keys) for n in names) * 6)
    ax[2].legend(frameon=False, fontsize=6.6, handlelength=1.0, borderaxespad=0.0, loc="upper center",
                 bbox_to_anchor=(0.5, -0.26), ncol=1, labelspacing=0.35)
    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=400)
    return fig
