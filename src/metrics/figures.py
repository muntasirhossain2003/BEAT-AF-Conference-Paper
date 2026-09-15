"""Required figures (Sec. 7.2) and the label-alignment sanity check (Sec. 8.2 step 1)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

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


def figure1(cfg, index, out=None):
    """Fig. 1: (a) framework, (b) soft occupancy and one-sided onset/offset targets around an annotated episode."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.set_axis_off()
    boxes = [(0.02, "30-s two-lead\ncausal windows\n$X_{t-(K-1)S}..X_t$"), (0.22, "1-D residual\nCNN encoder\n$e_t$"),
             (0.42, "unidirectional\nGRU\n$h_t$"), (0.62, "heads\n$p_t, p^{on}_t, p^{off}_t$"),
             (0.82, "causal\nstate decoder\n(episodes)")]
    for x, txt in boxes:
        a1.add_patch(FancyBboxPatch((x, 0.45), 0.16, 0.4, boxstyle="round,pad=0.01", fc="#eef3fb", ec="#3b6ea8"))
        a1.text(x + 0.08, 0.65, txt, ha="center", va="center", fontsize=6.5)
    for x in (0.18, 0.38, 0.58, 0.78):
        a1.annotate("", (x + 0.04, 0.65), (x, 0.65), arrowprops=dict(arrowstyle="->", lw=0.8))
    a1.text(0.5, 0.18, r"$\mathcal{L}=\mathcal{L}_{state}+\lambda_{tr}\mathcal{L}_{tr}+\lambda_B\mathcal{L}_{burden}"
                       r"+\lambda_T\mathcal{L}_{topo}+\lambda_S\mathcal{L}_{smooth}$", ha="center", fontsize=7)
    a1.set_title("(a) BEAT-AF framework", fontsize=8, loc="left")
    seg = index
    a2.plot(seg.t_s / 60, seg.r, label="occupancy $r_t$", color="k", lw=1)
    a2.plot(seg.t_s / 60, seg.q_on, label="onset $q^{on}_t$", color="tab:red", lw=1)
    a2.plot(seg.t_s / 60, seg.q_off, label="offset $q^{off}_t$", color="tab:blue", lw=1)
    a2.set_xlabel("decision time (min)")
    a2.legend(frameon=False, fontsize=6)
    a2.set_title("(b) boundary-aware targets", fontsize=8, loc="left")
    fig.tight_layout()
    if out:
        fig.savefig(out)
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
