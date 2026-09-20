"""Required figures (Sec. 7.2) and the label-alignment sanity check (Sec. 8.2 step 1)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

from src.metrics import evaluation as E

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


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

# one basic colour per stage: blue input, green encoder, orange temporal, purple heads, red decoder
STAGE = {"input": ("#1f77b4", "#dce9f5"), "encoder": ("#2ca02c", "#dff0df"), "temporal": ("#ff7f0e", "#ffeada"),
         "heads": ("#9467bd", "#ece4f5"), "decoder": ("#00868b", "#d9eef0"), "loss": ("#8c564b", "#f2e8e5")}


def _box(ax, x, y, w, h, text, fc=FILL, ec=EDGE, fs=6.2, style="round,pad=0.012", lw=0.7, ls="-", zorder=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=zorder + 1, color=INK,
            linespacing=1.35)
    return x + w, y + h / 2


def _arrow(ax, xy_from, xy_to, ls="-", lw=0.7, color=EDGE, rad=0.0, shrink=1.5, zorder=4, head=None):
    hw, hl = head or (0.10 + 0.16 * lw, 0.24 + 0.34 * lw)
    ax.annotate("", xy_to, xy_from, zorder=zorder,
                arrowprops=dict(arrowstyle=f"-|>,head_width={hw},head_length={hl}", lw=lw, color=color,
                                linestyle=ls, shrinkA=shrink, shrinkB=shrink, joinstyle="miter",
                                capstyle="butt", connectionstyle=f"arc3,rad={rad}"))


def _panel_a(ax, cfg, snippet=None):
    """Causal window sequence -> encoder (+ optional RR branch) -> unidirectional GRU -> three heads,
    joint losses and the causal state decoder (Sec. 5.3-5.9). One basic colour per stage."""
    mc, wc, lc, sc, dc = cfg["model"], cfg["windows"], cfg["loss"], cfg["signal"], cfg["decoder"]
    n_samp = int(wc["L_s"] * sc["target_fs"])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    # columns, chosen so that every box has a clear gap for its arrow
    W, E, G, H, D = (0.015, 0.150), (0.185, 0.335), (0.370, 0.520), (0.555, 0.690), (0.725, 0.995)
    BAND_LO, BAND_HI, PATH_Y = 0.425, 0.905, 0.700

    stages = [(W, "input  (Sec. 5.3)", "input"), (E, "encoder  (5.6)", "encoder"), (G, "temporal  (5.6)", "temporal"),
              (H, "heads  (5.6)", "heads"), (D, "decoder  (5.9)", "decoder")]
    for (x0, x1), label, key in stages:
        col, tint = STAGE[key]
        ax.add_patch(FancyBboxPatch((x0 - 0.008, BAND_LO), x1 - x0 + 0.016, BAND_HI - BAND_LO,
                                    boxstyle="round,pad=0.004", fc=tint, ec="none", zorder=0))
        ax.text((x0 + x1) / 2, 0.935, label, ha="center", fontsize=5.4, color=col, fontweight="bold", zorder=1)

    # --- input: stack of causal windows ending at the decision time t
    col, tint = STAGE["input"]
    for i, dx in enumerate((0.000, 0.011, 0.022)):
        ax.add_patch(FancyBboxPatch((W[0] + dx, 0.618 - dx * 0.9), W[1] - W[0] - 0.022, 0.160,
                                    boxstyle="round,pad=0.005", fc="white" if i < 2 else "#eef5fc",
                                    ec=col, lw=0.6, zorder=2 + i))
    if snippet is not None:
        x = np.asarray(snippet, float)
        x = (x - np.median(x)) / (5 * (np.std(x) + 1e-6))
        tt = np.linspace(W[0] + 0.030, W[1] - 0.004, len(x))
        for j, (off, c) in enumerate(((0.700, col), (0.650, "#7fb3d8"))):
            ax.plot(tt, off + 0.028 * np.clip(np.roll(x, j * len(x) // 3), -1, 1), lw=0.35, color=c, zorder=6)
    ax.text(W[0], 0.862, f"$K$={wc['K']} causal windows", ha="left", fontsize=5.3, color=INK)
    ax.text(W[0], 0.826, f"$L$={wc['L_s']} s, $S$={wc['S_s']} s, 2 leads", ha="left", fontsize=4.8, color="#4a5563")
    ax.annotate("", (W[1], 0.560), (W[0], 0.560),
                arrowprops=dict(arrowstyle="-|>,head_width=0.09,head_length=0.22", lw=0.6, color=col))
    ax.text(W[0], 0.520, "past only, up to $t$", ha="left", fontsize=4.8, color=col)

    # --- encoder and optional RR branch (Eq. 11)
    col, tint = STAGE["encoder"]
    _box(ax, E[0], 0.632, E[1] - E[0], 0.155, "residual CNN encoder\n" + str(mc["encoder_widths"]).replace(" ", "") +
         "\nGAP $\\rightarrow\\ \\mathbf{e}_t$", fs=5.2, fc="white", ec=col, lw=0.9)
    _box(ax, E[0], 0.478, E[1] - E[0], 0.105, "RR branch (optional)\n$g_\\phi(\\mathbf{u}_t)$",
         fs=5.0, fc="white", ec=col, lw=0.7, ls="--")
    _arrow(ax, (W[1] - 0.003, PATH_Y), (E[0], PATH_Y), lw=1.3, color=col)
    _arrow(ax, (W[1] - 0.003, 0.552), (E[0], 0.531), ls="--", lw=1.0, color=col)

    # --- temporal: unidirectional GRU (Eq. 12)
    col, tint = STAGE["temporal"]
    _box(ax, G[0], 0.580, G[1] - G[0], 0.205, "", fc="white", ec=col, lw=0.9, zorder=1)
    ax.text(np.mean(G), 0.755, "unidirectional GRU", ha="center", fontsize=5.3, color=col, fontweight="bold")
    ax.text(np.mean(G), 0.722, f"hidden {mc['gru_hidden']}", ha="center", fontsize=4.7, color="#4a5563")
    cells = np.linspace(G[0] + 0.030, G[1] - 0.030, 3)
    for k, cx_ in enumerate(cells):
        ax.add_patch(FancyBboxPatch((cx_ - 0.020, 0.645), 0.040, 0.048, boxstyle="round,pad=0.004",
                                    fc=tint, ec=col, lw=0.6, zorder=3))
        ax.text(cx_, 0.669, ["$h_{t-2S}$", "$h_{t-S}$", "$h_t$"][k], ha="center", va="center", fontsize=4.7, zorder=4)
        if k:
            _arrow(ax, (cells[k - 1] + 0.020, 0.669), (cx_ - 0.020, 0.669), lw=0.9, color=col, shrink=0)
    ax.text(np.mean(G), 0.607, "no future windows", ha="center", fontsize=4.8, color=col)
    _arrow(ax, (E[1], PATH_Y), (G[0], PATH_Y), lw=1.3, color=col)
    _arrow(ax, (E[1], 0.531), (G[0], 0.628), ls="--", lw=1.0, color=col, rad=0.2)

    # --- heads (Eqs. 13-15)
    col, tint = STAGE["heads"]
    for text, y in (("state $p_t$", 0.795), ("onset $p^{on}_t$", 0.700), ("offset $p^{off}_t$", 0.605)):
        _box(ax, H[0], y - 0.036, H[1] - H[0], 0.072, text, fs=5.3, fc=tint, ec=col, lw=0.8)
        _arrow(ax, (G[1], PATH_Y), (H[0] - 0.004, y), lw=1.1, color=col, rad=0.05 if y > PATH_Y else -0.05)

    # --- decoder (Eqs. 25-27)
    col, tint = STAGE["decoder"]
    _box(ax, D[0], 0.455, D[1] - D[0], 0.330, "", fc="white", ec=col, lw=0.9, zorder=1)
    ax.text(np.mean(D), 0.755, "causal state decoder", ha="center", fontsize=5.3, color=col, fontweight="bold")
    ax.text(np.mean(D), 0.722, r"$s_t=\alpha s_{t-S}+(1\!-\!\alpha)\,\mathrm{logit}\,p^{cal}_t$",
            ha="center", fontsize=4.7, color=INK)
    cx = (D[0] + 0.052, np.mean(D), D[1] - 0.052)
    for c, lab, fc, w in zip(cx, ("non-AF", "U", "AF"), ("white", "#f4f4f4", tint), (0.062, 0.030, 0.038)):
        ax.add_patch(Ellipse((c, 0.648), w, 0.050, fc=fc, ec=col, lw=0.7, zorder=3))
        ax.text(c, 0.648, lab, ha="center", va="center", fontsize=4.6, zorder=4, color=INK)
    _arrow(ax, (cx[0] + 0.032, 0.648), (cx[1] - 0.016, 0.648), lw=1.0, color=col, shrink=0)
    _arrow(ax, (cx[1] + 0.016, 0.648), (cx[2] - 0.020, 0.648), lw=1.0, color=col, shrink=0)
    ax.text(np.mean(cx[:2]), 0.688, r"$g^{on}\!\geq\!\theta_{on}$, $K_{on}\times$", ha="center", fontsize=4.3, color=col)
    # offset transition drawn as a clear path under the states, so it crosses nothing
    ax.plot([cx[2], cx[2], cx[0]], [0.623, 0.592, 0.592], lw=0.7, color=col, zorder=2, solid_capstyle="round")
    _arrow(ax, (cx[0], 0.592), (cx[0], 0.621), lw=1.0, color=col, shrink=0)
    ax.text(np.mean(cx), 0.566, r"$g^{off}\!\geq\!\theta_{off}$, $K_{off}\times$", ha="center", fontsize=4.3, color=col)
    ax.text(np.mean(D), 0.524, f"suppress $<D_{{min}}$, merge gaps $<G_{{merge}}$", ha="center", fontsize=4.5, color=INK)
    ax.text(np.mean(D), 0.483, "episodes, onset/offset, burden", ha="center", fontsize=5.0,
            color=col, fontweight="bold")
    _arrow(ax, (H[1], PATH_Y), (D[0], PATH_Y), lw=1.3, color=col)

    # --- tensor shapes, placed in the gaps between the stages
    for (x0, x1), txt in ((W, f"$(K,2,{n_samp})$"), (E, f"$(K,{mc['encoder_widths'][-1]})$"),
                          (G, f"$(K,{mc['gru_hidden']})$"), (H, r"$3\times(K,)$")):
        ax.text((x0 + x1) / 2, 0.437, txt, ha="center", fontsize=4.3, color="#5b6670", zorder=5)

    # --- expanded residual block
    col, tint = STAGE["encoder"]
    _box(ax, 0.015, 0.055, 0.465, 0.320, "", fc="#fbfdfb", ec=col, lw=0.8, zorder=0)
    ax.text(0.032, 0.336, "residual CNN encoder", fontsize=5.8, color=col, fontweight="bold")
    ax.text(0.215, 0.336, "one residual block, repeated 4 times", fontsize=4.6, color="#4a5563", va="baseline")
    ax.text(0.032, 0.300, f"widths {mc['encoder_widths']}, kernels {mc['encoder_kernels']}, "
                          f"strides {mc['encoder_strides']}", fontsize=4.3, color="#4a5563")
    labels = ["conv $k$", "GN", "GELU", f"drop {mc['dropout']:g}", "conv $k$", "GN"]
    lefts, bw = np.linspace(0.048, 0.352, 6), 0.046
    for lab, x0 in zip(labels, lefts):
        ax.add_patch(FancyBboxPatch((x0, 0.178), bw, 0.056, boxstyle="round,pad=0.003", fc=tint, ec=col, lw=0.6, zorder=2))
        ax.text(x0 + bw / 2, 0.206, lab, ha="center", va="center", fontsize=4.3, zorder=3, color=INK)
    for x0, x1 in zip(lefts[:-1] + bw, lefts[1:]):
        _arrow(ax, (x0, 0.206), (x1, 0.206), lw=0.9, color=col, shrink=0)
    ax.add_patch(plt.Circle((0.434, 0.206), 0.0105, fc="white", ec=col, lw=0.7, zorder=3))
    ax.text(0.434, 0.206, "+", ha="center", va="center", fontsize=5.4, zorder=4, color=col)
    _arrow(ax, (lefts[-1] + bw, 0.206), (0.423, 0.206), lw=0.9, color=col, shrink=0)
    _arrow(ax, (0.030, 0.206), (lefts[0], 0.206), lw=0.9, color=col, shrink=0)
    ax.plot([0.032, 0.032, 0.434], [0.203, 0.113, 0.113], lw=0.6, color=col, zorder=3, solid_capstyle="round")
    _arrow(ax, (0.434, 0.113), (0.434, 0.194), lw=0.9, color=col, shrink=0)
    ax.text(0.233, 0.086, "skip (1$\\times$1 conv when the shape changes)", fontsize=4.3, ha="center", color="#4a5563")

    # --- joint objective
    col, tint = STAGE["loss"]
    _box(ax, 0.515, 0.055, 0.480, 0.320, "", fc=tint, ec=col, lw=0.8, zorder=0)
    ax.text(0.532, 0.336, "joint objective  (Eq. 23)", fontsize=5.4, color=col, fontweight="bold")
    terms = [(r"$\mathcal{L}_{state}$", "soft occupancy BCE, Eq. 16", "1", STAGE["heads"][0]),
             (r"$\mathcal{L}_{tr}$", "focal onset/offset, Eq. 17", f"{lc['lambda_tr']:g}", STAGE["heads"][0]),
             (r"$\mathcal{L}_{burden}$", "chunk burden Huber, Eq. 19", f"{lc['lambda_B']:g}", STAGE["temporal"][0]),
             (r"$\mathcal{L}_{topo}$", "total-variation count, Eq. 21", f"{lc['lambda_T']:g}", STAGE["temporal"][0]),
             (r"$\mathcal{L}_{smooth}$", "stable-region, Eq. 22", f"{lc['lambda_S']:g}", STAGE["temporal"][0])]
    for i, (sym, desc, lam, c) in enumerate(terms):
        y = 0.288 - i * 0.046
        ax.text(0.534, y, sym, fontsize=5.0, va="center", color=c)
        ax.text(0.600, y, desc, fontsize=4.4, va="center", color="#4a5563")
        ax.text(0.985, y, rf"$\lambda={lam}$", fontsize=4.4, va="center", ha="right", color=col)
    _arrow(ax, (np.mean(H), 0.566), (0.706, 0.392), ls=(0, (1.6, 1.6)), lw=0.9, color=col, rad=-0.12,
           head=(0.16, 0.40), shrink=0)

    ax.text(0.0, 1.0, "(a)  BEAT-AF framework", fontsize=7.4, fontweight="bold", color=INK, va="top")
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
    for y, lab, va in ((tc["stable_high"], "stable AF", "bottom"), (tc["stable_low"], "stable non-AF", "top")):
        ax1.axhline(y, color="#8b95a1", lw=0.5, ls=":")
        ax1.text(0.985, y, lab, fontsize=4.7, va=va, ha="right", color="#4a5563", transform=ax1.get_yaxis_transform())
    ax1.text(0.02, 0.50, "transition", fontsize=4.7, color="#4a5563", transform=ax1.transAxes)
    ax1.set(ylim=(-0.05, 1.05), yticks=[0, 0.5, 1])
    ax1.set_ylabel("occupancy\n$r_t$  (Eq. 6)", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=2)

    # --- one-sided transition targets
    ax2.axvspan(0, b_min, color=AF_C, alpha=0.09, lw=0)
    ax2.plot(tmin, q_on, color=ACCENT, lw=1.0, label=r"$q^{on}_t$  (Eq. 8)")
    ax2.plot(tmin, q_off, color="#2f6f9f", lw=1.0, ls="--", label=r"$q^{off}_t$  (Eq. 9)")
    d = tc["delta_b_s"] / 60
    ax2.annotate("", (0, 1.14), (d, 1.14), arrowprops=dict(arrowstyle="<->,head_width=0.09", lw=0.6, color=ACCENT))
    ax2.text(d * 1.25, 1.14, rf"$\Delta_b$={tc['delta_b_s']:g} s, $\sigma_b$={tc['sigma_b_s']:g} s",
             fontsize=5.0, va="center", color=ACCENT)
    ax2.annotate("zero before\nthe boundary", (-0.28, 0.06), (-1.15, 0.52), fontsize=4.9, color="#4a5563",
                 arrowprops=dict(arrowstyle="-|>,head_width=0.09,head_length=0.22", lw=0.5, color="#8b95a1"))
    ax2.set(ylim=(-0.05, 1.42), yticks=[0, 0.5, 1])
    ax2.set_ylabel("transition\ntargets", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=2)
    ax2.set_xlabel("time relative to annotated onset $a_j$ (min)", fontsize=6.2)
    ax2.legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.3, borderaxespad=0.15, labelspacing=0.2)

    for ax in (ax0, ax1, ax2):
        ax.set_xlim(tmin[0], tmin[-1])
        ax.tick_params(labelsize=5.6)
        for x in (0.0, b_min):
            ax.axvline(x, color=AF_C, lw=0.6, ls=":")
    for ax in (ax0, ax1):
        ax.set_xticklabels([])
    ax0.text(0.0, 1.32, "(b)  boundary-aware targets", fontsize=7.4, fontweight="bold", color=INK,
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
    ax.set_title("(b)  boundary-aware targets", fontsize=7.4, fontweight="bold", loc="left", color=INK, pad=3)


def _save(fig, out):
    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=400)
    return fig


def figure1a(cfg, snippet=None, out=None):
    """Fig. 1a (Sec. 7.2): the causal framework, drawn as its own figure."""
    fig = plt.figure(figsize=(7.16, 3.35))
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


def representative_record(per_base, per_prop):
    """Reproducible choice for Fig. 2: record with the median improvement in burden absolute error."""
    a = per_base.set_index("record").burden_ae_pp
    b = per_prop.set_index("record").burden_ae_pp.loc[a.index]
    imp = (a - b).sort_values()
    return imp.index[len(imp) // 2]


def figure2(record, s_base, s_prop, eps_base, eps_prop, tab, out=None, names=("CNN-GRU", "BEAT-AF")):
    """Fig. 2: reference rhythm, baseline and BEAT-AF probabilities, decoded episodes, cumulative burden estimate."""
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw={"height_ratios": [0.5, 1, 1, 1]})
    h = lambda t: np.asarray(t) / 3600
    for r in tab.itertuples():
        col = {"afib": "tab:red", "afl": "tab:orange", "junctional": "tab:purple", "unknown": "0.8"}.get(r.rhythm)
        if col:
            ax[0].axvspan(h(r.start_s), h(r.end_s), color=col, lw=0)
    ax[0].set_yticks([])
    ax[0].set_ylabel("reference", rotation=0, ha="right")
    for i, (s, eps, nm) in enumerate(((s_base, eps_base, names[0]), (s_prop, eps_prop, names[1])), start=1):
        s = s[s.record == record]
        ax[i].plot(h(s.t_s), s.p_cal, lw=0.4, color="k")
        for a, b in eps:
            ax[i].axvspan(h(a), h(b), color="tab:red", alpha=0.25, lw=0)
        ax[i].set_ylim(0, 1)
        ax[i].set_ylabel(nm, rotation=0, ha="right")
    for s, eps, nm, col in ((s_base, eps_base, names[0], "tab:gray"), (s_prop, eps_prop, names[1], "tab:red")):
        s = s[(s.record == record) & s.valid]
        t = s.t_s.to_numpy()
        on = np.zeros(len(t), bool)
        for a, b in eps:
            on |= (t >= a) & (t < b)
        ax[3].plot(h(t), 100 * np.cumsum(on) / np.arange(1, len(t) + 1), color=col, lw=1, label=nm)
    s = s_prop[(s_prop.record == record) & s_prop.valid]
    ax[3].plot(h(s.t_s), 100 * np.cumsum(s.r >= 0.5) / np.arange(1, len(s) + 1), color="k", lw=1, ls="--", label="reference")
    ax[3].set_ylabel("cum. burden (%)", rotation=0, ha="right")
    ax[3].set_xlabel("time (h)")
    ax[3].legend(frameon=False, fontsize=6, ncol=3)
    fig.suptitle(f"Record {record}", fontsize=8)
    fig.tight_layout()
    if out:
        fig.savefig(out)
    return fig


def figure3(tradeoff, per_by_method, out=None):
    """Fig. 3: (a) false episodes vs episode sensitivity across decoder thresholds; (b) burden Bland-Altman;
    (c) fragmentation by episode-duration group."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for name, df in tradeoff.items():
        ax[0].plot(df.episode_sensitivity, df.fe24, marker="o", ms=2, lw=1, label=name)
    ax[0].set_xlabel("episode sensitivity")
    ax[0].set_ylabel("false episodes / 24 h")
    ax[0].legend(frameon=False, fontsize=6)
    ax[0].set_title("(a)", loc="left")
    for name, per in per_by_method.items():
        ba = E.bland_altman(per)
        ax[1].scatter(ba["mean"], ba["diff"], s=6, label=f"{name} (bias {ba['bias']:.1f})")
        ax[1].axhline(ba["bias"], lw=0.6, color=ax[1].collections[-1].get_facecolor()[0])
        for l in ba["loa"]:
            ax[1].axhline(l, lw=0.5, ls="--", color=ax[1].collections[-1].get_facecolor()[0])
    ax[1].set_xlabel("mean burden (%)")
    ax[1].set_ylabel("predicted - reference (pp)")
    ax[1].legend(frameon=False, fontsize=5)
    ax[1].set_title("(b)", loc="left")
    width = 0.8 / max(len(per_by_method), 1)
    for i, (name, per) in enumerate(per_by_method.items()):
        pooled = E.pooled_metrics(per)
        keys = [k for k in pooled if k.startswith("frag_") and k != "frag_record"]
        ax[2].bar(np.arange(len(keys)) + i * width, [pooled[k] for k in keys], width, label=name)
    ax[2].set_xticks(np.arange(len(keys)) + width * (len(per_by_method) - 1) / 2)
    ax[2].set_xticklabels([k.replace("frag_", "").replace("_", "-") + " s" for k in keys], rotation=30, fontsize=6)
    ax[2].set_ylabel("fragmentation index")
    ax[2].set_title("(c)", loc="left")
    fig.tight_layout()
    if out:
        fig.savefig(out)
    return fig
