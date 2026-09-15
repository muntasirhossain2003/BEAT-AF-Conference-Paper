"""Stage I: causal episode decoder (Sec. 5.9, Eqs. 25-27) and the decoding used by the baselines (Sec. 5.11).

All decoders consume a PredictionStream for ONE record (decision times ascending) and return
(episodes [(onset_s, offset_s)], z) where z in {0, 1, 2=U} per decision (NaN-free, invalid decisions carry -1).
"""
import math

import numpy as np

U = 2


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0


def _check_stream(t_s):
    if len(t_s) > 1 and np.any(np.diff(t_s) <= 0):
        raise ValueError("decision times must be strictly increasing within a record")


def postprocess(episodes, D_min_s=0.0, G_merge_s=0.0):
    """Merge gaps shorter than G_merge, then suppress episodes shorter than D_min (decoder hyperparameters)."""
    merged = []
    for a, b in episodes:
        if merged and G_merge_s > 0 and a - merged[-1][1] < G_merge_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= D_min_s]


def causal_state_decoder(t_s, p_cal, p_on, p_off, valid, alpha, beta, theta_on, theta_off, K_on, K_off,
                         D_min_s=0.0, G_merge_s=0.0):
    """Finite-state decoder using only probabilities up to each decision time.

    s_t = alpha s_{t-S} + (1 - alpha) logit(p_cal)                        (25)
    non-AF: g_on  = beta sigma(s_t) + (1 - beta) p_on, confirm after K_on consecutive g_on >= theta_on   (26)
    AF:     g_off = beta [1 - sigma(s_t)] + (1 - beta) p_off, confirm after K_off consecutive decisions  (27)
    Transition time is backdated to the first decision of the successful run (never earlier).
    If transition heads are absent (p_on/p_off None) the evidence reduces to beta = 1."""
    t_s = np.asarray(t_s, float)
    _check_stream(t_s)
    n = len(t_s)
    if p_on is None:
        p_on = p_off = np.zeros(n)
        beta = 1.0
    x = _logit(np.asarray(p_cal, float)).tolist()
    p_on, p_off, t_l, valid = np.asarray(p_on).tolist(), np.asarray(p_off).tolist(), t_s.tolist(), np.asarray(valid).tolist()
    z = np.full(n, -1, dtype=np.int8)
    state, s, run, run_start, onset = 0, 0.0, 0, None, None
    episodes = []
    last_valid = None
    for i in range(n):
        if not valid[i]:
            continue
        last_valid = t_l[i]
        s = alpha * s + (1 - alpha) * x[i]
        if state == 0:
            g = beta * _sigmoid(s) + (1 - beta) * p_on[i]
            thr, need = theta_on, K_on
        else:
            g = beta * (1 - _sigmoid(s)) + (1 - beta) * p_off[i]
            thr, need = theta_off, K_off
        if g >= thr:
            run += 1
            if run == 1:
                run_start = t_l[i]
            if run >= need:
                if state == 0:
                    state, onset = 1, run_start
                else:
                    state = 0
                    episodes.append((onset, run_start))
                run = 0
                z[i] = state
            else:
                z[i] = U
        else:
            run = 0
            z[i] = state
    if state == 1 and last_valid is not None:
        episodes.append((onset, last_valid))
    return postprocess(episodes, D_min_s, G_merge_s), z


def runs_to_episodes(t_s, on, valid):
    """Contiguous positive decisions -> episodes [first positive decision time, first negative decision time)."""
    t_s = np.asarray(t_s, float)
    _check_stream(t_s)
    episodes, start, last = [], None, None
    for i in np.flatnonzero(valid):
        if on[i] and start is None:
            start = t_s[i]
        elif not on[i] and start is not None:
            episodes.append((start, t_s[i]))
            start = None
        last = t_s[i]
    if start is not None:
        episodes.append((start, last))
    return episodes


def threshold_decoder(t_s, p, valid, threshold=0.5, D_min_s=0.0, G_merge_s=0.0):
    """No-decoder ablation / plain thresholding of calibrated probabilities."""
    on = np.asarray(p) >= threshold
    z = np.where(valid, on.astype(np.int8), -1)
    return postprocess(runs_to_episodes(t_s, on, valid), D_min_s, G_merge_s), z


def causal_median_decoder(t_s, p, valid, k, threshold=0.5, D_min_s=0.0, G_merge_s=0.0):
    """Median-filter baseline: causal median over the current and k-1 previous valid decisions."""
    p = np.asarray(p, float)
    vi = np.flatnonzero(valid)
    pm = p.copy()
    pv = p[vi]
    for j in range(len(vi)):
        pm[vi[j]] = np.median(pv[max(0, j - k + 1):j + 1])
    return threshold_decoder(t_s, pm, valid, threshold, D_min_s, G_merge_s)


def hysteresis_decoder(t_s, p, valid, theta_on, theta_off, D_min_s=0.0, G_merge_s=0.0):
    """Ordinary hysteresis baseline: enter AF when p >= theta_on, leave when p < theta_off (fixed thresholds)."""
    p = np.asarray(p, float)
    on = np.zeros(len(p), dtype=bool)
    state = False
    for i in np.flatnonzero(valid):
        state = p[i] >= theta_on if not state else p[i] >= theta_off
        on[i] = state
    z = np.where(valid, on.astype(np.int8), -1)
    return postprocess(runs_to_episodes(t_s, on, valid), D_min_s, G_merge_s), z


def decode_stream(stream, spec):
    """Dispatch on a decoder spec dict: {"kind": "state"|"threshold"|"median"|"hysteresis", ...params}.
    stream: DataFrame for one record with t_s, valid, p_cal and optionally p_on, p_off."""
    t, v, p = stream.t_s.to_numpy(), stream.valid.to_numpy(bool), stream.p_cal.to_numpy()
    kw = {k: spec.get(k, 0.0) for k in ("D_min_s", "G_merge_s")}
    kind = spec["kind"]
    if kind == "state":
        has_tr = "p_on" in stream and stream.p_on.notna().all()
        return causal_state_decoder(t, p, stream.p_on.to_numpy() if has_tr else None,
                                    stream.p_off.to_numpy() if has_tr else None, v, spec["alpha"], spec["beta"],
                                    spec["theta_on"], spec["theta_off"], int(spec["K_on"]), int(spec["K_off"]), **kw)
    if kind == "threshold":
        return threshold_decoder(t, p, v, spec.get("threshold", 0.5), **kw)
    if kind == "median":
        return causal_median_decoder(t, p, v, int(spec["k"]), spec.get("threshold", 0.5), **kw)
    if kind == "hysteresis":
        return hysteresis_decoder(t, p, v, spec["theta_on"], spec["theta_off"], **kw)
    raise ValueError(kind)
