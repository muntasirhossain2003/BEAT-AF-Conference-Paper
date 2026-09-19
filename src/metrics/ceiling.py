"""Attainable episode-metric ceiling of a causal window-based detector.

The reference episode list (Sec. 4.2) keeps every non-AF gap, however short, while a decision at time t
sees only the window [t-L, t]. A gap much shorter than L therefore leaves the reference occupancy target
r_t (Eq. 6) above the decision threshold, so the two episodes it separates cannot be resolved by ANY
detector operating on those windows.

Thresholding the reference occupancy target itself gives a perfect window-level detector, and scoring it
with the Sec. 6 metrics gives the ceiling those metrics can reach at a given window length. This is a
property of the annotations and the analysis geometry, not of a model, so it needs no training and does
not depend on the cross-validation folds.
"""
import copy

import numpy as np
import pandas as pd

from src.audit import annotations as ann
from src.decode.decoder import postprocess, runs_to_episodes
from src.metrics import evaluation as E
from src.preprocess import windows as W
from src.preprocess.signals import load_cached


def gap_distribution(cfg, db, records):
    """Length of every non-AF gap between consecutive annotated AF intervals, with the reference
    occupancy dip it produces at the configured window length."""
    fs, L = cfg["signal"]["target_fs"], cfg["windows"]["L_s"]
    rows = []
    for rec in records:
        sig, meta = load_cached(cfg, db, rec)
        idx = W.build_window_index(cfg, rec, sig.shape[-1], meta)
        t, r = idx.t_s.to_numpy(), idx.r.to_numpy()
        eps = ann.af_intervals(meta["intervals"])
        for (a1, b1), (a2, b2) in zip(eps[:-1], eps[1:]):
            m = (t > b1) & (t < a2)
            if a2 - b1 > 0 and m.any():
                rows.append({"record": rec, "gap_s": a2 - b1, "r_min_in_gap": r[m].min(), "L_s": L})
    return pd.DataFrame(rows)


def episode_ceiling(cfg, db, records, window_lengths=(10, 30, 60), threshold=0.5):
    """Episode metrics of a perfect window-level detector at each window length."""
    out = []
    for L in window_lengths:
        c = copy.deepcopy(cfg)
        c["windows"]["L_s"] = L
        rows = []
        for rec in records:
            sig, meta = load_cached(c, db, rec)
            idx = W.build_window_index(c, rec, sig.shape[-1], meta)
            valid = idx.valid.to_numpy()
            eps = postprocess(runs_to_episodes(idx.t_s.to_numpy(), idx.r.to_numpy() >= threshold, valid),
                              c["episodes"]["min_duration_s"], 0.0)
            grid = E.record_grid(meta, c["signal"]["target_fs"], c["evaluation"]["burden_grid_s"],
                                 c["windows"]["invalid_channel_frac"])
            z = np.where(valid, (idx.r.to_numpy() >= threshold).astype(np.int8), -1)
            rows.append(E.evaluate_record(rec, eps, z, idx.rename(columns={"r": "r"}), meta["intervals"], grid, c))
        pooled = E.pooled_metrics(pd.DataFrame(rows))
        out.append({"L_s": L, **{k: pooled[k] for k in ("episode_sensitivity", "sens_long", "episode_precision",
                                                        "fe24", "fragmentation", "merging", "burden_mae_pp",
                                                        "onset_mae_s", "offset_mae_s")}})
    return pd.DataFrame(out)
