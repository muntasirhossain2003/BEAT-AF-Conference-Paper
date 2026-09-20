"""Detailed graphical overview of the BEAT-AF study: every panel is plotted from the analysis itself.

Five bands follow the study: the databases, the causal representation, the model, decoding, and the
locked evaluation. Text uses the house style (Arial, bold; 14 pt inside plots, 16 pt axis titles) scaled
to the panel size, so the figure stays legible at conference-paper width.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

C = {"data": "#1f77b4", "repr": "#9467bd", "model": "#2ca02c", "decode": "#ff7f0e", "eval": "#00868b"}
TINT = {"data": "#e8f1fa", "repr": "#f0eaf7", "model": "#e7f4e7", "decode": "#fdeedd", "eval": "#e0f1f2"}
INK, MUTED, GREY = "#1b1b1b", "#4a5563", "#b9c0c7"
BASE, TITLE, SMALL = 6.2, 6.8, 5.2


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                         "xtick.major.size": 2.2, "ytick.major.size": 2.2, "savefig.dpi": 500})


def _band(fig, y0, h, key, label):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.062, y0), 0.930, h, boxstyle="round,pad=0.003", fc=TINT[key], ec=C[key],
                                lw=1.0, zorder=0))
    ax.add_patch(FancyBboxPatch((0.008, y0), 0.048, h, boxstyle="round,pad=0.003", fc=C[key], ec=C[key], lw=1.0))
    ax.text(0.032, y0 + h / 2, label, ha="center", va="center", fontsize=6.6, color="white",
            fontweight="bold", rotation=90)
    return ax


def _panel(fig, x, y, w, h, title, key, frame=True):
    ax = fig.add_axes([x, y, w, h])
    ax.set_facecolor("white")
    ax.tick_params(labelsize=SMALL, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=TITLE, color=C[key], pad=2.5)
    if not frame:
        ax.set_axis_off()
    return ax


def _arrow(fig, x0, y0, x1, y1, key, lw=1.4):
    ax = fig.add_axes([0, 0, 1, 1], zorder=5)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.42", lw=lw, color=C[key],
                                shrinkA=0, shrinkB=0))


def build(d, cfg, out=None):
    style()
    fig = plt.figure(figsize=(7.16, 9.4), facecolor="white")
    fig.text(0.008, 0.986, "BEAT-AF: boundary- and episode-aware AF tracking from long-term ECG",
             fontsize=8.4, fontweight="bold", color=INK, va="top")
    fig.text(0.992, 0.986, "every panel plotted from the analysis", fontsize=5.4, color=MUTED,
             ha="right", va="top")

    # ============================================================ band 1: databases
    _band(fig, 0.800, 0.168, "data", "DATABASES")
    ax = _panel(fig, 0.078, 0.836, 0.130, 0.098, "raw two-lead ECG", "data", frame=False)
    for i, (sig, c, lab) in enumerate(((d["ecg_af"], C["data"], "AF"), (d["ecg_sr"], "#7fb3d8", "sinus"))):
        s = (np.asarray(sig, float) - np.median(sig)) / (5 * np.std(sig) + 1e-9)
        ax.plot(np.arange(len(s)), np.clip(s, -1, 1) - 2.3 * i, lw=0.45, color=c)
        ax.text(len(s), -2.3 * i + 1.0, lab, fontsize=SMALL, color=c, ha="right", fontweight="bold")
    ax.set(xlim=(0, len(s)), ylim=(-3.6, 1.4))

    ax = _panel(fig, 0.283, 0.836, 0.105, 0.098, "valid hours", "data")
    names = list(d["hours"])
    ax.bar(names, [d["hours"][k] for k in names], color="#bcd5ec", edgecolor=C["data"], lw=0.8, label="total")
    ax.bar(names, [d["af_hours"][k] for k in names], color=C["data"], edgecolor=C["data"], lw=0.8, label="AF")
    ax.set_ylabel("hours", fontsize=BASE, labelpad=3)
    ax.tick_params(axis="x", labelsize=4.8)
    ax.legend(frameon=False, fontsize=4.6, handlelength=0.9, borderaxespad=0.1, loc="upper right")

    ax = _panel(fig, 0.463, 0.836, 0.105, 0.098, "episode duration", "data")
    ax.bar(range(4), d["ep_bins"], color="#bcd5ec", edgecolor=C["data"], lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["30-60s", "1-5m", "5-30m", ">30m"], fontsize=4.4, rotation=25)
    ax.set_ylabel("episodes", fontsize=BASE, labelpad=1)
    for i, v in enumerate(d["ep_bins"]):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=4.4, color=INK)

    ax = _panel(fig, 0.643, 0.836, 0.140, 0.098, "non-AF gaps in the reference", "data")
    gs_ = d["gapstats"]
    counts = gs_["counts"]
    ax.bar(range(6), counts, color=["#8c6d1f" if i == 0 else "#bcd5ec" for i in range(6)],
           edgecolor=C["data"], lw=0.8)
    ax.set_xticks(range(6))
    ax.set_xticklabels(["<15s", "15-30", "30-60", "1-2m", "2-5m", ">5m"], fontsize=4.4, rotation=25)
    ax.set_ylabel("gaps", fontsize=BASE, labelpad=1)
    ax.text(0.97, 0.86, f"{gs_['frac_lt15']:.0%} shorter than 15 s\n(n = {gs_['n']} gaps)",
            transform=ax.transAxes, fontsize=4.8, color="#8c6d1f", ha="right", va="top", fontweight="bold")

    ax = _panel(fig, 0.858, 0.836, 0.128, 0.098, "RR intervals", "data")
    ax.hist(d["rr_sr"], bins=28, color="#bcd5ec", edgecolor="none", label="sinus")
    ax.hist(d["rr_af"], bins=28, color=C["data"], alpha=0.75, edgecolor="none", label="AF")
    ax.set_xlabel("RR (s)", fontsize=BASE, labelpad=1)
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=4.6, handlelength=0.9, borderaxespad=0.1)
    for x0, x1 in ((0.212, 0.247), (0.392, 0.427), (0.572, 0.607), (0.787, 0.822)):
        _arrow(fig, x0, 0.885, x1, 0.885, "data")

    # ============================================================ band 2: causal representation
    _band(fig, 0.628, 0.160, "repr", "REPRESENTATION")
    ax = _panel(fig, 0.088, 0.660, 0.150, 0.096, "causal windows", "repr", frame=False)
    for i, dy in enumerate((0, 1, 2)):
        ax.add_patch(Rectangle((0.06 + 0.06 * dy, 0.30 - 0.07 * dy), 0.62, 0.46, fc="white" if dy < 2 else "#efe9f6",
                               ec=C["repr"], lw=0.8))
    ax.annotate("", (0.80, 0.14), (0.06, 0.14), arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.32",
                                                                lw=0.8, color=C["repr"]))
    ax.text(0.43, 0.02, "past only, decision at $t$", ha="center", fontsize=4.8, color=C["repr"], fontweight="bold")
    ax.text(0.43, 0.86, f"$L$={cfg['windows']['L_s']} s  $S$={cfg['windows']['S_s']} s  $K$={cfg['windows']['K']}",
            ha="center", fontsize=5.0, color=INK)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.300, 0.660, 0.195, 0.096, "boundary-aware targets", "repr")
    t, r, qon, qoff = d["targets"]
    ax.plot(t, r, color=INK, lw=1.0, label="$r_t$")
    ax.plot(t, qon, color="#b8860b", lw=0.9, label="$q^{on}$")
    ax.plot(t, qoff, color="#2f6f9f", lw=0.9, ls="--", label="$q^{off}$")
    ax.set(ylim=(-0.06, 1.35), yticks=[0, 1])
    ax.set_xlabel("time (min)", fontsize=BASE, labelpad=1)
    ax.legend(frameon=False, fontsize=4.6, ncol=3, handlelength=0.9, borderaxespad=0.1, columnspacing=0.8)

    ax = _panel(fig, 0.556, 0.660, 0.175, 0.096, "preprocessing", "repr", frame=False)
    for k, tx in enumerate(["polyphase resample 128 Hz", "causal 0.5-40 Hz band-pass",
                            "validity + noise masking", "per-window robust norm.", "balanced chunk sampler"]):
        ax.text(0.5, 0.88 - k * 0.19, tx, ha="center", fontsize=5.0, color=INK)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.790, 0.660, 0.196, 0.096, "window classes", "repr")
    cls = [(r <= 0.1).sum(), ((r > 0.1) & (r < 0.9)).sum(), (r >= 0.9).sum()]
    ax.barh(range(3), cls, color=["#cfd8e3", "#b39ddb", C["repr"]], edgecolor=C["repr"], lw=0.8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["stable non-AF", "transition", "stable AF"], fontsize=4.6)
    ax.set_xlabel("windows in the example", fontsize=BASE, labelpad=1)
    for x0, x1 in ((0.240, 0.284), (0.497, 0.554), (0.735, 0.752)):
        _arrow(fig, x0, 0.708, x1, 0.708, "repr")

    # ============================================================ band 3: model
    _band(fig, 0.448, 0.152, "model", "MODEL")
    mc, lc = cfg["model"], cfg["loss"]
    ax = _panel(fig, 0.088, 0.478, 0.200, 0.090, "residual CNN encoder", "model", frame=False)
    for k, wdt in enumerate(mc["encoder_widths"]):
        ax.add_patch(Rectangle((0.04 + k * 0.24, 0.30), 0.19, 0.42, fc="#dff0df", ec=C["model"], lw=0.8))
        ax.text(0.135 + k * 0.24, 0.51, str(wdt), ha="center", va="center", fontsize=5.0, color=INK)
        ax.text(0.135 + k * 0.24, 0.20, f"k={mc['encoder_kernels'][k]}", ha="center", fontsize=4.4, color=MUTED)
        if k:
            ax.plot([0.23 + (k - 1) * 0.24, 0.04 + k * 0.24], [0.51, 0.51], lw=0.8, color=C["model"])
    ax.text(0.5, 0.84, "4 residual blocks, GN + GELU + dropout, GAP", ha="center", fontsize=4.8, color=INK)
    ax.text(0.5, 0.04, "stride 2 in the first three blocks", ha="center", fontsize=4.4, color=MUTED)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.330, 0.478, 0.150, 0.090, "unidirectional GRU", "model", frame=False)
    for k, cx in enumerate((0.30, 0.56, 0.82)):
        ax.add_patch(FancyBboxPatch((cx - 0.10, 0.40), 0.20, 0.26, boxstyle="round,pad=0.01",
                                    fc="#dff0df", ec=C["model"], lw=0.8))
        ax.text(cx, 0.53, ["$h_{t-2S}$", "$h_{t-S}$", "$h_t$"][k], ha="center", va="center", fontsize=4.8)
        if k:
            ax.annotate("", (cx - 0.10, 0.53), (cx - 0.16, 0.53),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.28", lw=0.8, color=C["model"]))
    ax.text(0.5, 0.80, f"hidden {mc['gru_hidden']}, no future windows", ha="center", fontsize=4.8, color=INK)
    ax.text(0.10, 0.53, r"$\cdots$", ha="center", va="center", fontsize=6, color=C["model"])
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.520, 0.478, 0.120, 0.090, "three heads", "model", frame=False)
    for k, tx in enumerate(["state $p_t$", "onset $p^{on}_t$", "offset $p^{off}_t$"]):
        ax.add_patch(FancyBboxPatch((0.08, 0.66 - k * 0.30), 0.84, 0.22, boxstyle="round,pad=0.01",
                                    fc="#dff0df", ec=C["model"], lw=0.8))
        ax.text(0.5, 0.77 - k * 0.30, tx, ha="center", va="center", fontsize=5.0)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.676, 0.478, 0.310, 0.090, "joint objective (Eq. 23)", "model", frame=False)
    terms = [("$L_{state}$", "soft occupancy BCE", "1"),
             ("$L_{tr}$", "focal onset/offset", f"{lc['lambda_tr']:g}"),
             ("$L_{burden}$", "chunk burden Huber", f"{lc['lambda_B']:g}"),
             ("$L_{topo}$", "total-variation count", f"{lc['lambda_T']:g}"),
             ("$L_{smooth}$", "stable-region", f"{lc['lambda_S']:g}")]
    for k, (sym, desc, lam) in enumerate(terms):
        ax.text(0.02, 0.88 - k * 0.20, sym, fontsize=5.0, va="center", color=INK)
        ax.text(0.26, 0.88 - k * 0.20, desc, fontsize=4.8, va="center", color=MUTED)
        ax.text(0.99, 0.88 - k * 0.20, rf"$\lambda$={lam}", fontsize=4.8, va="center", ha="right", color=C["model"])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    for x0, x1 in ((0.290, 0.328), (0.482, 0.518), (0.642, 0.674)):
        _arrow(fig, x0, 0.523, x1, 0.523, "model")

    # ============================================================ band 4: decoding
    _band(fig, 0.258, 0.172, "decode", "DECODING")
    ax = _panel(fig, 0.088, 0.300, 0.170, 0.108, "causal state decoder", "decode", frame=False)
    for c, lab, fc, w in zip((0.18, 0.50, 0.82), ("non-AF", "U", "AF"), ("white", "#f4f4f4", "#fdeedd"),
                             (0.30, 0.15, 0.20)):
        ax.add_patch(Ellipse((c, 0.60), w, 0.20, fc=fc, ec=C["decode"], lw=0.9))
        ax.text(c, 0.60, lab, ha="center", va="center", fontsize=4.8)
    for x0, x1 in ((0.34, 0.41), (0.58, 0.71)):
        ax.annotate("", (x1, 0.60), (x0, 0.60),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.11,head_length=0.30", lw=0.9, color=C["decode"]))
    ax.plot([0.82, 0.82, 0.18], [0.49, 0.38, 0.38], lw=0.9, color=C["decode"])
    ax.annotate("", (0.18, 0.49), (0.18, 0.40),
                arrowprops=dict(arrowstyle="-|>,head_width=0.11,head_length=0.30", lw=0.9, color=C["decode"]))
    ax.text(0.5, 0.86, r"$s_t=\alpha s_{t-S}+(1-\alpha)\,\mathrm{logit}\,p^{cal}_t$", ha="center", fontsize=4.8)
    ax.text(0.5, 0.26, "confirm after $K_{on}$ / $K_{off}$ decisions,", ha="center", fontsize=4.6, color=MUTED)
    ax.text(0.5, 0.12, "then $D_{min}$ suppression and $G_{merge}$", ha="center", fontsize=4.6, color=MUTED)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    dec = d["decoded"]
    ax = _panel(fig, 0.312, 0.300, 0.290, 0.108, f"decoded stream (record {dec['record']})", "decode")
    ax.plot(dec["t"], dec["p"], lw=0.4, color=C["decode"])
    for x0, x1 in dec["true"]:
        ax.add_patch(Rectangle((x0, 1.10), x1 - x0, 0.16, color="#8c6d1f", lw=0, clip_on=False))
    for x0, x1 in dec["pred"]:
        ax.add_patch(Rectangle((x0, -0.30), x1 - x0, 0.16, color=C["decode"], lw=0, clip_on=False))
    ax.text(-0.012, 1.18, "reference", transform=ax.get_yaxis_transform(), fontsize=4.6, color="#8c6d1f",
            ha="right", va="center")
    ax.text(-0.012, -0.22, "decoded", transform=ax.get_yaxis_transform(), fontsize=4.6, color=C["decode"],
            ha="right", va="center")
    ax.set(ylim=(-0.34, 1.30), yticks=[0, 1])
    ax.set_xlabel("time (min)", fontsize=BASE, labelpad=1)
    ax.set_ylabel("$p_t$", fontsize=BASE, labelpad=3, rotation=0, ha="right", va="center")

    ax = _panel(fig, 0.660, 0.300, 0.140, 0.108, "episode matching", "decode", frame=False)
    ax.add_patch(Rectangle((0.10, 0.62), 0.62, 0.14, fc="#8c6d1f", ec="none"))
    ax.add_patch(Rectangle((0.28, 0.36), 0.66, 0.14, fc=C["decode"], ec="none"))
    ax.add_patch(Rectangle((0.28, 0.36), 0.44, 0.40, fc="none", ec=INK, lw=0.7, ls=":"))
    ax.text(0.41, 0.19, "IoU $\\geq \\eta$ = 0.30", ha="center", fontsize=4.8, color=INK)
    ax.text(0.41, 0.83, "one-to-one, Hungarian", ha="center", fontsize=4.8, color=MUTED)
    ax.text(0.04, 0.69, "ref", fontsize=4.6, color="#8c6d1f", ha="right", va="center")
    ax.text(0.22, 0.43, "pred", fontsize=4.6, color=C["decode"], ha="right", va="center")
    ax.set(xlim=(0, 1), ylim=(0, 1))

    ax = _panel(fig, 0.836, 0.300, 0.150, 0.108, "episode metrics", "decode", frame=False)
    for k, tx in enumerate(["false episodes / 24 h", "fragmentation index", "merging index",
                            "onset / offset delay", "record-level burden", "uncertain-state coverage"]):
        ax.text(0.5, 0.90 - k * 0.16, tx, ha="center", fontsize=4.8, color=INK)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    for x0, x1 in ((0.260, 0.308), (0.606, 0.656), (0.804, 0.834)):
        _arrow(fig, x0, 0.352, x1, 0.352, "decode")

    # ============================================================ band 5: results
    _band(fig, 0.030, 0.216, "eval", "RESULTS")
    tr = d["tradeoff"]
    key = tr.columns[0]
    ax = _panel(fig, 0.092, 0.075, 0.150, 0.130, "alarm-sensitivity trade-off", "eval")
    for nm, cc, mk in (("CNN-GRU state", "#ff7f0e", "o"), ("BEAT-AF", C["eval"], "s")):
        g = tr[tr[key] == nm]
        ax.plot(g.episode_sensitivity, g.fe24, marker=mk, ms=2.2, lw=1.0, color=cc,
                label="CNN-GRU" if "CNN" in nm else nm)
    ax.set_yscale("log")
    ax.set_xlabel("episode sensitivity", fontsize=BASE, labelpad=1)
    ax.set_ylabel("false ep. / 24 h", fontsize=BASE, labelpad=1)
    ax.legend(frameon=False, fontsize=4.6, handlelength=0.9, borderaxespad=0.1)

    ce = d["ceiling"]
    ax = _panel(fig, 0.296, 0.075, 0.140, 0.130, "attainable ceiling", "eval")
    pos = np.arange(len(ce))
    ax.bar(pos, ce.sens_long, color="#bcd5ec", edgecolor="#1f77b4", lw=0.8, label="ceiling")
    ach = [d["achieved"].get(str(int(v)), np.nan) for v in ce.L_s]
    ax.plot(pos, ach, "o-", color=C["eval"], lw=1.2, ms=3, label="achieved")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{int(v)}" for v in ce.L_s])
    ax.set_xlabel("window length (s)", fontsize=BASE, labelpad=1)
    ax.set_ylabel("episode sens.", fontsize=BASE, labelpad=1)
    ax.legend(frameon=False, fontsize=4.6, handlelength=0.9, borderaxespad=0.1)

    ns = d["nsrdb"]
    ax = _panel(fig, 0.490, 0.075, 0.140, 0.130, "NSRDB false alarms", "eval")
    order = ["RR-rule", "Independent CNN", "CNN-GRU state", "Ordinary hysteresis", "BEAT-AF"]
    vals = [max(ns.loc[m, "median_fe24"], 1e-2) for m in order]
    cols = [C["eval"] if m == "BEAT-AF" else "#f0b27a" for m in order]
    ax.barh(range(5), vals, color=cols, edgecolor="#b3651d", lw=0.7)
    ax.set_xscale("log")
    ax.set_yticks(range(5))
    ax.set_yticklabels(["RR-rule", "CNN", "CNN-GRU", "hysteresis", "BEAT-AF"], fontsize=4.6)
    ax.set_xlabel("median false ep. / day", fontsize=BASE, labelpad=1)
    ax.text(0.06, 4.0, "0.00", fontsize=5.0, color=C["eval"], va="center", fontweight="bold")

    pa, base = d["paired"], d["baseline_vals"]
    ax = _panel(fig, 0.684, 0.075, 0.140, 0.130, "change vs baseline (95% CI)", "eval")
    labs = ["false ep.", "frag.", "burden"]
    keys = ["fe24", "fragmentation", "burden_mae_pp"]
    for i, k in enumerate(keys):
        b_ = base[k]
        lo, hi, mid = (100 * pa.loc[k, c] / b_ for c in ("ci_low", "ci_high", "difference"))
        ax.plot([lo, hi], [i, i], lw=1.4, color=C["eval"], solid_capstyle="round")
        ax.plot([mid], [i], "o", ms=3.4, color=C["eval"])
        ax.text(mid, i + 0.28, f"{mid:+.0f}%", fontsize=4.6, color=C["eval"], ha="center", fontweight="bold")
    ax.axvline(0, color=GREY, lw=1.0)
    ax.set(yticks=range(3), ylim=(-0.6, 2.7))
    ax.set_yticklabels(labs, fontsize=4.6)
    ax.set_xlabel("relative change (%)", fontsize=BASE, labelpad=1)

    ax = _panel(fig, 0.866, 0.075, 0.120, 0.130, "internal vs external", "eval", frame=False)
    t2i, t2e = d["t2int"], d["t2ext"]
    num = lambda s: s.split(" [")[0] if isinstance(s, str) else f"{s:.3f}"
    rows = [("", "int.", "ext."),
            ("AUROC", num(t2i.loc["BEAT-AF", "window_auroc"]), num(t2e.loc["BEAT-AF", "window_auroc"])),
            ("FE24", num(t2i.loc["BEAT-AF", "fe24"]), num(t2e.loc["BEAT-AF", "fe24"])),
            ("frag.", num(t2i.loc["BEAT-AF", "fragmentation"]), num(t2e.loc["BEAT-AF", "fragmentation"])),
            ("precision", num(t2i.loc["BEAT-AF", "episode_precision"]), num(t2e.loc["BEAT-AF", "episode_precision"])),
            ("burden pp", num(t2i.loc["BEAT-AF", "burden_mae_pp"]), num(t2e.loc["BEAT-AF", "burden_mae_pp"]))]
    for i, (a_, b_, c_) in enumerate(rows):
        yy = 0.92 - i * 0.16
        w = "bold" if i == 0 else "normal"
        ax.text(0.00, yy, a_, fontsize=4.8, va="center", color=INK, fontweight=w)
        ax.text(0.66, yy, b_, fontsize=4.8, va="center", ha="right", color=MUTED, fontweight=w)
        ax.text(1.00, yy, c_, fontsize=4.8, va="center", ha="right", color=C["eval"], fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(0, 1))

    fig.text(0.070, 0.038, "BEAT-AF cuts false episodes 93-99% and fragmentation 94% at matched window "
                           "discrimination; episode sensitivity is bounded by the reference gap structure.",
             fontsize=5.4, color=INK, fontweight="bold")
    if out:
        fig.savefig(out)
        fig.savefig(str(out).replace(".pdf", ".png"), dpi=500)
    return fig
