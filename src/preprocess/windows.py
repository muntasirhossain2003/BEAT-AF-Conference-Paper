"""Stages C-E: causal windows, sequence construction (Sec. 5.3), boundary-aware targets (Sec. 5.4)
and the optional RR feature branch (Sec. 5.5). Produces the WindowIndex object (Sec. 10.1)."""
import numpy as np
import pandas as pd

from src.audit import annotations as ann

RR_FEATURES = ["median_rr", "iqr_rr", "sdnn", "rmssd", "cv", "pnn50", "tpr", "cosen"]


def decision_times(n_samples, fs, L_s, S_s):
    """Decision time t = final sample of the window W_t = [t-L, t] (Eq. 4); t on a stride-S grid."""
    L, S = int(L_s * fs), int(S_s * fs)
    ends = np.arange(L, n_samples + 1, S)
    return ends - L, ends


def occupancy_targets(y, starts, ends):
    """Eq. (6): r_t = integral of v*y over W_t / integral of v over W_t, v = valid reference label."""
    v = (y >= 0).astype(np.int64)
    af = (y == 1).astype(np.int64)
    cv, ca = np.concatenate([[0], np.cumsum(v)]), np.concatenate([[0], np.cumsum(af)])
    nv = cv[ends] - cv[starts]
    r = np.where(nv > 0, (ca[ends] - ca[starts]) / np.maximum(nv, 1), 0.0)
    return r, nv / (ends - starts)


def transition_targets(t_s, boundaries_s, delta_b, sigma_b):
    """Eqs. (8)-(9): one-sided Gaussian targets, positive only for 0 <= t - a_j <= delta_b."""
    q = np.zeros(len(t_s))
    for a in boundaries_s:
        d = t_s - a
        m = (d >= 0) & (d <= delta_b)
        q[m] = np.maximum(q[m], np.exp(-d[m] ** 2 / (2 * sigma_b ** 2)))
    return q


def window_class(r, lo=0.1, hi=0.9):
    """Eq. (7): 0 stable non-AF, 1 transition, 2 stable AF."""
    return np.where(r <= lo, 0, np.where(r >= hi, 2, 1))


def segments(valid):
    """Segment id per window: consecutive valid windows share an id; invalid windows get -1.
    Sequences never cross recording boundaries (one index per record) or invalid gaps."""
    seg = np.full(len(valid), -1, dtype=np.int64)
    sid, prev = -1, False
    for i, ok in enumerate(valid):
        if ok and not prev:
            sid += 1
        if ok:
            seg[i] = sid
        prev = ok
    return seg


def sample_entropy(x, m, r):
    n = len(x)
    if n < m + 2:
        return np.nan

    def count(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        d = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=-1)
        return (d <= r).sum() - len(emb)

    B, A = count(m), count(m + 1)
    return -np.log(A / B) if A > 0 and B > 0 else np.nan


def rr_features(peaks_s, m=1, r_s=0.030, min_beats=5):
    """Eq. (10) RR intervals and the Sec. 5.5 feature vector; returns (features, mask)."""
    if len(peaks_s) < min_beats:
        return np.full(len(RR_FEATURES), np.nan), 0.0
    d = np.diff(peaks_s)
    dd = np.diff(d)
    mean = d.mean()
    tp = np.sum((d[1:-1] - d[:-2]) * (d[1:-1] - d[2:]) > 0) if len(d) >= 3 else 0
    se = sample_entropy(d, m, r_s)
    cosen = se + np.log(2 * r_s) - np.log(mean) if np.isfinite(se) else np.nan
    f = np.array([np.median(d), np.subtract(*np.percentile(d, [75, 25])), d.std(ddof=1) if len(d) > 1 else np.nan,
                  np.sqrt(np.mean(dd ** 2)) if len(dd) else np.nan, d.std(ddof=1) / mean if len(d) > 1 else np.nan,
                  np.mean(np.abs(dd) > 0.05) if len(dd) else np.nan, tp / max(len(d) - 2, 1), cosen])
    return f, 1.0


def build_window_index(cfg, record, sig_len, meta, invalid_frac=None, peak_key="rpeaks"):
    """WindowIndex: record, start/end samples, decision time, occupancy/onset/offset targets, quality mask,
    segment id and (optionally) RR features, computed only from samples inside [t-L, t]."""
    fs = cfg["signal"]["target_fs"]
    wc, tc = cfg["windows"], cfg["targets"]
    invalid_frac = wc["invalid_channel_frac"] if invalid_frac is None else invalid_frac
    starts, ends = decision_times(sig_len, fs, wc["L_s"], wc["S_s"])
    y = meta["y"][:sig_len]
    r, label_frac = occupancy_targets(y, starts, ends)
    cvalid = np.concatenate([np.zeros((2, 1)), np.cumsum(meta["valid"][:, :sig_len], axis=1)], axis=1)
    ch_valid = (cvalid[:, ends] - cvalid[:, starts]) / (ends - starts)
    t_s = ends / fs
    tab = meta["intervals"]
    ons, offs = ann.boundary_times(tab, sig_len / fs)
    q_on = transition_targets(t_s, ons, tc["delta_b_s"], tc["sigma_b_s"])
    q_off = transition_targets(t_s, offs, tc["delta_b_s"], tc["sigma_b_s"])
    valid = (ch_valid.min(axis=0) >= 1 - invalid_frac) & (label_frac >= wc["min_label_frac"])
    # ignored-rhythm confounder share (junctional/AFL/unknown) inside each window
    cat = meta["cat"][:sig_len]
    cj = np.concatenate([[0], np.cumsum(cat == ann.JUNC)])
    cl = np.concatenate([[0], np.cumsum(cat == ann.AFL)])
    idx = pd.DataFrame({"record": record, "start": starts, "end": ends, "t_s": t_s, "r": r, "q_on": q_on, "q_off": q_off,
                        "label_frac": label_frac, "valid_ch0": ch_valid[0], "valid_ch1": ch_valid[1], "valid": valid,
                        "cls": window_class(r, tc["stable_low"], tc["stable_high"]),
                        "junc_frac": (cj[ends] - cj[starts]) / (ends - starts),
                        "afl_frac": (cl[ends] - cl[starts]) / (ends - starts)})
    idx["segment"] = segments(valid)
    # reference boundary inside (t - S, t]: used by the stable-region smoothness mask (Eq. 22)
    bnd = np.sort(np.concatenate([ons, offs]))
    idx["boundary"] = np.searchsorted(bnd, t_s, side="right") - np.searchsorted(bnd, t_s - wc["S_s"], side="right") > 0
    if cfg["rr"]["enabled"] or peak_key != "rpeaks":
        peaks = meta[peak_key]
        rc = cfg["rr"]
        feats = np.full((len(idx), len(RR_FEATURES)), np.nan)
        fmask = np.zeros(len(idx))
        lo, hi = np.searchsorted(peaks, starts), np.searchsorted(peaks, ends)
        for i in range(len(idx)):
            if valid[i]:
                feats[i], fmask[i] = rr_features(peaks[lo[i]:hi[i]] / fs, rc["sampen_m"], rc["sampen_r_s"], rc["min_beats"])
        for j, name in enumerate(RR_FEATURES):
            idx[name] = feats[:, j]
        idx["rr_mask"] = fmask
    return idx


def chunk_ends(index, K):
    """Row positions whose K-window causal context lies inside one valid segment (Eq. 5)."""
    seg = index["segment"].to_numpy()
    pos = np.arange(K - 1, len(seg))
    ok = (seg[pos] >= 0) & (seg[pos] == seg[pos - (K - 1)])
    return pos[ok]


def chunk_category(index, ends, K):
    """Balanced-sampler strata: 0 stable non-AF, 1 stable AF, 2 onset neighbourhood, 3 offset neighbourhood."""
    r, qon, qoff = (index[c].to_numpy() for c in ("r", "q_on", "q_off"))
    cat = np.empty(len(ends), dtype=np.int64)
    for i, e in enumerate(ends):
        sl = slice(e - K + 1, e + 1)
        if qon[sl].max() > 0:
            cat[i] = 2
        elif qoff[sl].max() > 0:
            cat[i] = 3
        else:
            cat[i] = 1 if r[sl].mean() >= 0.5 else 0
    return cat
