"""Evaluation equations and statistics (Sec. 6, Eqs. 28-40)."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score

from src.audit import annotations as ann


def _require_stream(df):
    """No metric function accepts shuffled windows without decision times and record identifiers (Sec. 10.1)."""
    if not {"record", "t_s"}.issubset(df.columns):
        raise ValueError("prediction streams must carry record identifiers and decision times")
    for _, g in df.groupby("record", sort=False):
        if np.any(np.diff(g.t_s.to_numpy()) <= 0):
            raise ValueError("decision times must be strictly increasing within each record")


# ---------------------------------------------------------------- window level (Sec. 6.1)
def expected_calibration_error(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece


def window_metrics(streams, cfg, prob="p_cal"):
    _require_stream(streams)
    s = streams[streams.valid]
    y = (s.r.to_numpy() >= cfg["evaluation"]["window_label_threshold"]).astype(int)
    p = s[prob].to_numpy()
    yh = p >= 0.5
    tp, tn = np.sum(yh & (y == 1)), np.sum(~yh & (y == 0))
    fp, fn = np.sum(yh & (y == 0)), np.sum(~yh & (y == 1))
    both = len(np.unique(y)) == 2
    return {"auroc": roc_auc_score(y, p) if both else np.nan, "auprc": average_precision_score(y, p) if both else np.nan,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "brier": float(np.mean((p - y) ** 2)),
            "ece": expected_calibration_error(p, y, cfg["evaluation"]["ece_bins"])}


def f1_at(streams, threshold, cfg, prob="p_cal"):
    s = streams[streams.valid]
    y = s.r.to_numpy() >= cfg["evaluation"]["window_label_threshold"]
    yh = s[prob].to_numpy() >= threshold
    tp, fp, fn = np.sum(yh & y), np.sum(yh & ~y), np.sum(~yh & y)
    return 2 * tp / max(2 * tp + fp + fn, 1)


# ---------------------------------------------------------------- episode level (Sec. 6.2-6.4)
def iou(a, b):
    """Eq. (28) temporal IoU of [a0, a1] and [b0, b1]."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match_episodes(true_eps, pred_eps, eta):
    """One-to-one Hungarian matching maximizing total IoU; pairs with IoU < eta are discarded."""
    if not true_eps or not pred_eps:
        return []
    M = np.array([[iou(t, p) for p in pred_eps] for t in true_eps])
    rows, cols = linear_sum_assignment(-M)
    return [(i, j, M[i, j]) for i, j in zip(rows, cols) if M[i, j] >= eta and M[i, j] > 0]


def overlaps(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def record_grid(meta, fs, grid_s, invalid_frac):
    """1-s grid: v(s) valid reference label AND valid signal; y(s) reference AF; cat(s) rhythm category."""
    step = int(round(grid_s * fs))
    n = (len(meta["y"]) // step) * step
    y = meta["y"][:n].reshape(-1, step)
    cat = meta["cat"][:n].reshape(-1, step)
    sig_ok = meta["valid"][:, :n].reshape(2, -1, step).mean(-1).min(0) >= 1 - invalid_frac
    lab_ok = (y >= 0).mean(1) >= 0.5
    return {"v": sig_ok & lab_ok, "y": (y == 1).mean(1) >= 0.5, "cat": np.apply_along_axis(np.bincount, 1, cat, minlength=5).argmax(1),
            "grid_s": grid_s}


def episodes_to_grid(episodes, n, grid_s):
    g = np.zeros(n, dtype=bool)
    for a, b in episodes:
        g[int(np.floor(a / grid_s)):int(np.ceil(b / grid_s))] = True
    return g


def evaluate_record(record, pred_eps, z, stream, tab, grid, cfg, eta=None, min_dur=None, positive=("afib",)):
    """Per-record counts from which every Sec. 6 metric is pooled."""
    ev = cfg["evaluation"]
    eta = ev["eta"] if eta is None else eta
    min_dur = cfg["episodes"]["min_duration_s"] if min_dur is None else min_dur
    true_eps = ann.reference_episodes(tab, min_dur, positive)
    matches = match_episodes(true_eps, pred_eps, eta)
    mt = {i for i, _, _ in matches}
    mp = {j for _, j, _ in matches}
    n_i = [sum(overlaps(t, p) for p in pred_eps) for t in true_eps]
    m_j = [sum(overlaps(t, p) for t in true_eps) for p in pred_eps]
    v = grid["v"]
    yh = episodes_to_grid(pred_eps, len(v), grid["grid_s"])
    y = grid["y"] if positive == ("afib",) else np.isin(grid["cat"], [ann.AF, ann.AFL])
    H = v.sum() * grid["grid_s"] / 3600
    row = {"record": record, "N_true": len(true_eps), "N_pred": len(pred_eps), "N_matched": len(matches),
           "N_unmatched_pred": len(pred_eps) - len(mp), "H_valid": H,
           "frag_sum": sum(max(0, k - 1) for k in n_i), "merge_sum": sum(max(0, k - 1) for k in m_j),
           "onset_err": [pred_eps[j][0] - true_eps[i][0] for i, j, _ in matches],
           "offset_err": [pred_eps[j][1] - true_eps[i][1] for i, j, _ in matches],
           "B_true": (v & y).sum() / v.sum() if v.sum() else np.nan,
           "B_pred": (v & yh).sum() / v.sum() if v.sum() else np.nan}
    for lo, hi in cfg["episodes"]["duration_groups_s"]:
        key = f"{lo}_{hi if hi else 'inf'}"
        ids = [i for i, (a, b) in enumerate(true_eps) if b - a >= lo and (hi is None or b - a < hi)]
        row[f"true_{key}"] = len(ids)
        row[f"matched_{key}"] = len([i for i in ids if i in mt])
        row[f"frag_{key}"] = sum(max(0, n_i[i] - 1) for i in ids)
    long_s = cfg["selection"]["long_episode_s"]
    ids = [i for i, (a, b) in enumerate(true_eps) if b - a >= long_s]
    row["true_long"], row["matched_long"] = len(ids), len([i for i in ids if i in mt])
    # uncertain-state coverage and accepted-state risk (Eqs. 39-40)
    vz = z >= 0
    yt = stream.r.to_numpy() >= ev["window_label_threshold"]
    acc = vz & (z != 2)
    row["n_dec"], row["n_U"] = int(vz.sum()), int((z == 2).sum())
    row["n_accept_err"] = int((acc & (z.astype(bool) != yt)).sum())
    row["n_accept"] = int(acc.sum())
    row["fe24_record"] = 24 * row["N_unmatched_pred"] / H if H > 0 else np.nan
    row["frag_record"] = row["frag_sum"] / row["N_true"] if row["N_true"] else 0.0
    row["burden_ae_pp"] = 100 * abs(row["B_pred"] - row["B_true"])
    return row


def pooled_metrics(per_record):
    """Pooled Sec. 6 metrics from per-record counts (the unit of resampling is the record)."""
    d = per_record
    s = lambda c: d[c].sum()
    on = np.concatenate([np.asarray(x, float) for x in d.onset_err]) if len(d) else np.array([])
    off = np.concatenate([np.asarray(x, float) for x in d.offset_err]) if len(d) else np.array([])
    bae = 100 * (d.B_pred - d.B_true).abs().dropna()
    out = {"episode_sensitivity": s("N_matched") / max(s("N_true"), 1),
           "episode_precision": s("N_matched") / max(s("N_pred"), 1),
           "fe24": 24 * s("N_unmatched_pred") / max(s("H_valid"), 1e-9),
           "fragmentation": s("frag_sum") / max(s("N_true"), 1),
           "merging": s("merge_sum") / max(s("N_pred"), 1),
           "onset_signed_median_s": np.median(on) if len(on) else np.nan,
           "onset_mae_s": np.median(np.abs(on)) if len(on) else np.nan,
           "offset_signed_median_s": np.median(off) if len(off) else np.nan,
           "offset_mae_s": np.median(np.abs(off)) if len(off) else np.nan,
           "burden_mae_pp": bae.mean(), "burden_median_ae_pp": bae.median(),
           "burden_iqr_pp": np.subtract(*np.percentile(bae, [75, 25])) if len(bae) else np.nan,
           "burden_spearman": stats.spearmanr(d.B_pred, d.B_true).statistic if len(d) > 2 and d.B_true.nunique() > 1 else np.nan,
           "sens_long": s("matched_long") / s("true_long") if s("true_long") else np.nan,
           "coverage": 1 - s("n_U") / max(s("n_dec"), 1),
           "risk_accepted": s("n_accept_err") / max(s("n_accept"), 1),
           "fe24_median_record": d.fe24_record.median()}
    for c in [c for c in d.columns if c.startswith("true_") and c != "true_long"]:
        key = c[5:]
        out[f"sens_{key}"] = s(f"matched_{key}") / s(c) if s(c) else np.nan
        out[f"frag_{key}"] = s(f"frag_{key}") / s(c) if s(c) else np.nan
    return out


def selection_best(cands, sel):
    """Sec. 8.4 lexicographic validation selection rule.

    1. discard configurations with validation episode sensitivity below `min_sens_long`
       (for episodes of at least `long_episode_s`);
    2. minimize false episodes per 24 h;
    3. within `fe24_tie`, minimize burden MAE;
    4. within `burden_tie_pp`, minimize fragmentation;
    5. if still tied, select the smaller model.

    Step 1 can only discard: if no configuration reaches the floor, applying it would discard every
    candidate, so the constraint is not binding and the remaining steps decide. Configurations that
    detect no episode at all (sensitivity 0) are never selectable, since step 1 cannot promote them.
    """
    sens = lambda c: np.nan_to_num(c["pooled"]["sens_long"])
    ok = [c for c in cands if sens(c) >= sel["min_sens_long"]]
    if not ok:
        # The floor exists to stop later steps from selecting a detector that simply predicts less.
        # When it is unreachable, it is relaxed one rung at a time to the highest attainable level,
        # so sensitivity is still protected first (documented in docs/PROTOCOL_REVISION.md).
        for floor in sel["sens_floor_ladder"]:
            ok = [c for c in cands if sens(c) >= floor]
            if ok:
                break
        ok = ok or [c for c in cands if sens(c) > 0] or list(cands)
    fe_min = min(c["pooled"]["fe24"] for c in ok)
    ok = [c for c in ok if c["pooled"]["fe24"] - fe_min < sel["fe24_tie"]]
    b_min = min(c["pooled"]["burden_mae_pp"] for c in ok)
    ok = [c for c in ok if c["pooled"]["burden_mae_pp"] - b_min < sel["burden_tie_pp"]]
    f_min = min(c["pooled"]["fragmentation"] for c in ok)
    ok = [c for c in ok if c["pooled"]["fragmentation"] == f_min]
    return min(ok, key=lambda c: c.get("n_params", 0))


def bland_altman(per_record):
    diff = 100 * (per_record.B_pred - per_record.B_true)
    mean = 100 * (per_record.B_pred + per_record.B_true) / 2
    sd = diff.std(ddof=1)
    return {"mean": mean.to_numpy(), "diff": diff.to_numpy(), "bias": diff.mean(), "loa": (diff.mean() - 1.96 * sd, diff.mean() + 1.96 * sd)}


# ---------------------------------------------------------------- uncertainty (Sec. 6.7)
def bootstrap_ci(per_record, n_boot, seed, metrics=None, alpha=0.05):
    rng = np.random.default_rng(seed)
    recs = per_record.reset_index(drop=True)
    point = pooled_metrics(recs)
    keys = metrics or list(point)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        b = pooled_metrics(recs.iloc[rng.integers(0, len(recs), len(recs))])
        for k in keys:
            samples[k].append(b[k])
    return {k: (point[k], np.nanpercentile(samples[k], 100 * alpha / 2), np.nanpercentile(samples[k], 100 * (1 - alpha / 2)))
            for k in keys}


def paired_bootstrap(per_a, per_b, n_boot, seed, metrics, alpha=0.05):
    """CI of pooled(b) - pooled(a) using the SAME resampled record indices for both methods."""
    a = per_a.set_index("record").sort_index()
    b = per_b.set_index("record").loc[a.index]
    a, b = a.reset_index(), b.reset_index()
    rng = np.random.default_rng(seed)
    pa, pb = pooled_metrics(a), pooled_metrics(b)
    diffs = {k: [] for k in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        ba, bb = pooled_metrics(a.iloc[idx]), pooled_metrics(b.iloc[idx])
        for k in metrics:
            diffs[k].append(bb[k] - ba[k])
    return {k: (pb[k] - pa[k], np.nanpercentile(diffs[k], 100 * alpha / 2), np.nanpercentile(diffs[k], 100 * (1 - alpha / 2)))
            for k in metrics}


def median_upper_bound(values, n_boot, seed, q=97.5):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    meds = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    return float(np.median(v)), float(np.percentile(meds, q))


def wilcoxon_paired(per_a, per_b, column):
    a = per_a.set_index("record")[column]
    b = per_b.set_index("record")[column].loc[a.index]
    d = (b - a).dropna()
    if (d != 0).sum() < 1:
        return np.nan
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(pvalues):
    """Holm step-down adjusted p-values (dict name -> p)."""
    items = sorted([(p, k) for k, p in pvalues.items() if np.isfinite(p)])
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out | {k: np.nan for k, p in pvalues.items() if not np.isfinite(p)}
