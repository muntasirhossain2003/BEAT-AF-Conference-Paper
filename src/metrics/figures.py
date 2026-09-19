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


INK, EDGE, FILL, ACCENT, AF_C = "#1b1b1b", "#31537a", "#eaf0f8", "#b5462f", "#c0392b"


def _box(ax, x, y, w, h, text, fc=FILL, ec=EDGE, fs=6.2, style="round,pad=0.012", lw=0.7, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3, color=INK, linespacing=1.35)
    return x + w, y + h / 2


def _arrow(ax, xy_from, xy_to, ls="-", lw=0.7, color=EDGE, rad=0.0):
    ax.annotate("", xy_to, xy_from, zorder=1,
                arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.28", lw=lw, color=color,
                                linestyle=ls, shrinkA=1.5, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}"))


def _panel_a(ax, cfg, snippet=None):
    """Causal window sequence -> encoder (+ optional RR branch) -> unidirectional GRU -> three heads,
    joint losses and the causal state decoder (Sec. 5.3-5.9)."""
    mc, wc, lc = cfg["model"], cfg["windows"], cfg["loss"]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    # non-overlapping columns: windows | encoder | GRU | heads | decoder
    W, E, G, H, D = (0.020, 0.160), (0.200, 0.350), (0.390, 0.550), (0.590, 0.725), (0.762, 0.999)

    # --- causal window sequence ending at the decision time t
    for i, dx in enumerate((0.000, 0.013, 0.026)):
        ax.add_patch(FancyBboxPatch((W[0] + dx, 0.560 - dx * 0.8), W[1] - W[0] - 0.026, 0.175,
                                    boxstyle="round,pad=0.006", fc="white" if i < 2 else FILL, ec=EDGE,
                                    lw=0.55, zorder=2 + i))
    if snippet is not None:
        x = np.asarray(snippet, float)
        x = (x - np.median(x)) / (5 * (np.std(x) + 1e-6))
        tt = np.linspace(W[0] + 0.036, W[1] - 0.006, len(x))
        for j, (off, col) in enumerate(((0.645, INK), (0.585, "#7b8794"))):
            ax.plot(tt, off + 0.035 * np.clip(np.roll(x, j * len(x) // 3), -1, 1), lw=0.3, color=col, zorder=5)
    ax.text(W[0], 0.815, f"$K$={wc['K']} causal windows", ha="left", fontsize=5.4, color=INK)
    ax.text(W[0], 0.777, f"$L$={wc['L_s']} s, $S$={wc['S_s']} s, 2 leads", ha="left", fontsize=4.9, color="#4a5563")
    ax.annotate("", (W[1], 0.525), (W[0], 0.525), arrowprops=dict(arrowstyle="-|>,head_width=0.09,head_length=0.22",
                                                                  lw=0.5, color="#8b95a1"))
    ax.text(W[0], 0.487, "past only, up to $t$", ha="left", fontsize=4.9, color="#4a5563")

    # --- encoder and optional RR branch (Eq. 11)
    _box(ax, E[0], 0.600, E[1] - E[0], 0.155, "residual CNN\n" + str(mc["encoder_widths"]).replace(" ", "") +
         "\nGAP $\\rightarrow\\ \\mathbf{e}_t$", fs=5.2)
    _box(ax, E[0], 0.400, E[1] - E[0], 0.110, "RR branch\n(optional) $g_\\phi(\\mathbf{u}_t)$", fc="white", ls="--", fs=5.0)
    _arrow(ax, (W[1] - 0.004, 0.660), (E[0], 0.678))
    _arrow(ax, (W[1] - 0.004, 0.520), (E[0], 0.455), ls="--")

    # --- unidirectional GRU (Eq. 12)
    _box(ax, G[0], 0.560, G[1] - G[0], 0.195, "", fc="white")
    ax.text(np.mean(G), 0.726, "unidirectional GRU", ha="center", fontsize=5.3, color=INK)
    cells = np.linspace(G[0] + 0.030, G[1] - 0.030, 3)
    for k, cx in enumerate(cells):
        ax.add_patch(FancyBboxPatch((cx - 0.021, 0.618), 0.042, 0.052, boxstyle="round,pad=0.005",
                                    fc=FILL, ec=EDGE, lw=0.55, zorder=3))
        ax.text(cx, 0.644, ["$h_{t-2S}$", "$h_{t-S}$", "$h_t$"][k], ha="center", va="center", fontsize=4.9, zorder=4)
        if k:
            _arrow(ax, (cells[k - 1] + 0.021, 0.644), (cx - 0.021, 0.644), lw=0.55)
    ax.text(np.mean(G), 0.584, "no future windows", ha="center", fontsize=4.9, color="#4a5563")
    _arrow(ax, (E[1], 0.678), (G[0], 0.665))
    _arrow(ax, (E[1], 0.455), (G[0], 0.600), ls="--", rad=0.18)

    # --- three heads (Eqs. 13-15)
    heads = [("state $p_t$", 0.715), ("onset $p^{on}_t$", 0.625, ), ("offset $p^{off}_t$", 0.535)]
    for text, y in heads:
        _box(ax, H[0], y - 0.035, H[1] - H[0], 0.070, text, fs=5.3)
        _arrow(ax, (G[1], 0.650), (H[0], y), rad=0.05 if y > 0.65 else -0.05)

    # --- joint objective (Eq. 23)
    _box(ax, E[0], 0.085, H[1] - E[0], 0.150,
         r"$\mathcal{L}=\mathcal{L}_{state}+\lambda_{tr}\mathcal{L}_{tr}+\lambda_{B}\mathcal{L}_{burden}"
         r"+\lambda_{T}\mathcal{L}_{topo}+\lambda_{S}\mathcal{L}_{smooth}$" + "\n"
         + rf"$\lambda_{{tr}}\!=\!{lc['lambda_tr']:g},\ \lambda_B\!=\!{lc['lambda_B']:g},\ "
           rf"\lambda_T\!=\!{lc['lambda_T']:g},\ \lambda_S\!=\!{lc['lambda_S']:g}$",
         fc="#fbf4f1", ec=ACCENT, fs=5.3)
    _arrow(ax, (np.mean(H), 0.500), (np.mean(H), 0.237), ls=":", lw=0.55, color=ACCENT)

    # --- causal episode decoder (Eqs. 25-27)
    _box(ax, D[0], 0.415, D[1] - D[0], 0.340, "", fc="white")
    ax.text(np.mean(D), 0.726, "causal state decoder", ha="center", fontsize=5.3, color=INK)
    ax.text(np.mean(D), 0.686, r"$s_t=\alpha s_{t-S}+(1\!-\!\alpha)\,\mathrm{logit}\,p^{cal}_t$", ha="center", fontsize=4.7)
    cx = np.linspace(D[0] + 0.055, D[1] - 0.055, 3)
    for c, lab, fc, w in zip(cx, ("non-AF", "U", "AF"), ("white", "#f4f4f4", FILL), (0.078, 0.040, 0.046)):
        ax.add_patch(Ellipse((c, 0.596), w, 0.062, fc=fc, ec=EDGE, lw=0.55, zorder=3))
        ax.text(c, 0.596, lab, ha="center", va="center", fontsize=4.6, zorder=4)
    _arrow(ax, (cx[0] + 0.040, 0.596), (cx[1] - 0.021, 0.596), lw=0.55)
    _arrow(ax, (cx[1] + 0.021, 0.596), (cx[2] - 0.024, 0.596), lw=0.55)
    _arrow(ax, (cx[2], 0.570), (cx[0], 0.570), lw=0.55, rad=0.5)
    ax.text(np.mean(D), 0.512, r"$g^{on}_t\!\geq\!\theta_{on}$ for $K_{on}$ decisions", ha="center", fontsize=4.7)
    ax.text(np.mean(D), 0.476, r"$g^{off}_t\!\geq\!\theta_{off}$ for $K_{off}$ decisions", ha="center", fontsize=4.7)
    ax.text(np.mean(D), 0.437, "episodes, onset/offset, burden", ha="center", fontsize=4.9, color=ACCENT)
    _arrow(ax, (H[1], 0.625), (D[0], 0.625))

    ax.text(0.0, 1.0, "(a)  BEAT-AF framework", fontsize=7.4, fontweight="bold", color=INK, va="top")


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


def figure1(cfg, index, snippet=None, onset_s=None, offset_s=None, out=None):
    """Fig. 1 (Sec. 7.2): (a) framework and (b) soft occupancy with one-sided onset/offset targets.

    index: WindowIndex rows around one annotated episode; snippet: raw ECG samples drawn inside the window stack.
    """
    fig = plt.figure(figsize=(7.16, 2.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.24, left=0.012, right=0.988, top=0.90, bottom=0.165)
    _panel_a(fig.add_subplot(gs[0]), cfg, snippet)
    onset_s = index.t_s.iloc[0] if onset_s is None else onset_s
    offset_s = index.t_s.iloc[-1] if offset_s is None else offset_s
    _panel_b(fig.add_subplot(gs[1]), cfg, index.t_s.to_numpy(), index.r.to_numpy(),
             index.q_on.to_numpy(), index.q_off.to_numpy(), onset_s, offset_s)
    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=400)
    return fig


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
