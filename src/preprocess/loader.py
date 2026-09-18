"""Record store, balanced causal chunk sampler (Sec. 5.3) and stream extraction for inference."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from src.preprocess import windows as W
from src.preprocess.signals import load_cached
from src.utils import ROOT

_SHARED = {}


class RecordStore:
    """Holds memory-mapped cached signals, metadata and the WindowIndex of each record for one config."""

    def __init__(self, cfg, db, records, peak_key="rpeaks", invalid_frac=None):
        self.cfg, self.db, self.records = cfg, db, list(records)
        self.fs = cfg["signal"]["target_fs"]
        self.L = int(cfg["windows"]["L_s"] * self.fs)
        self.sig, self.meta, self.index = {}, {}, {}
        key = json.dumps([cfg["preprocessing_version"], cfg["signal"], cfg["windows"], cfg["targets"], cfg["rr"],
                          peak_key, invalid_frac], sort_keys=True)
        cache = ROOT / cfg["paths"]["data_cache"] / "window_index" / hashlib.sha256(key.encode()).hexdigest()[:16] / db
        cache.mkdir(parents=True, exist_ok=True)
        for r in self.records:
            if (db, r) not in _SHARED:   # signals/metadata are shared by every store; only the WindowIndex differs
                _SHARED[(db, r)] = load_cached(cfg, db, r)
            s, m = _SHARED[(db, r)]
            self.sig[r], self.meta[r] = s, m
            f = cache / f"{r}.pkl"
            if f.exists():
                self.index[r] = pd.read_pickle(f)
            else:
                self.index[r] = W.build_window_index(cfg, r, s.shape[-1], m, invalid_frac=invalid_frac, peak_key=peak_key)
                self.index[r].to_pickle(f)
        self.rr_stats = None

    # ---- RR feature standardization (fit on training records only) ----
    def fit_rr(self):
        feats = np.concatenate([self.index[r][W.RR_FEATURES].to_numpy() for r in self.records])
        self.rr_stats = (np.nanmean(feats, 0), np.nanstd(feats, 0) + 1e-6)
        return self.rr_stats

    def rr_input(self, rec, rows, stats):
        if "rr_mask" not in self.index[rec]:
            return np.zeros((len(rows), 2 * len(W.RR_FEATURES) + 1), np.float32)
        f = self.index[rec][W.RR_FEATURES].to_numpy()[rows]
        miss = np.isnan(f)
        z = np.where(miss, 0.0, (f - stats[0]) / stats[1])
        m = self.index[rec]["rr_mask"].to_numpy()[rows][:, None]
        return np.concatenate([z, miss.astype(float), m], 1).astype(np.float32)

    def windows(self, rec, rows):
        """Signal and per-sample validity for windows at WindowIndex rows -> [n, 2, L]."""
        idx = self.index[rec]
        st = idx["start"].to_numpy()[rows]
        x = np.stack([self.sig[rec][:, s:s + self.L] for s in st]).astype(np.float32)
        m = np.stack([self.meta[rec]["valid"][:, s:s + self.L] for s in st]).astype(np.float32)
        return x, m

    def targets(self, rec, rows):
        idx = self.index[rec]
        return {k: idx[k].to_numpy()[rows].astype(np.float32) for k in ("r", "q_on", "q_off", "label_frac")} | {
            "cls": idx["cls"].to_numpy()[rows], "boundary": idx["boundary"].to_numpy()[rows]}


class BalancedChunkSampler:
    """Draws, in equal proportions, stable non-AF, stable AF, onset-neighbourhood and offset-neighbourhood chunks.
    Within a stratum a record is drawn uniformly, so long records or stable rhythms cannot dominate."""

    def __init__(self, store, K, seed):
        self.store, self.K = store, K
        self.rng = np.random.default_rng(seed)
        self.pool = {c: {} for c in range(4)}
        for r in store.records:
            ends = W.chunk_ends(store.index[r], K)
            if len(ends) == 0:
                continue
            cats = W.chunk_category(store.index[r], ends, K)
            for c in range(4):
                if (cats == c).any():
                    self.pool[c][r] = ends[cats == c]
        self.strata = [c for c in range(4) if self.pool[c]]

    def sample(self, n):
        out = []
        for i in range(n):
            c = self.strata[i % len(self.strata)] if i < len(self.strata) else self.rng.choice(self.strata)
            recs = list(self.pool[c])
            r = recs[self.rng.integers(len(recs))]
            e = self.pool[c][r][self.rng.integers(len(self.pool[c][r]))]
            out.append((r, int(e)))
        return out

    def batch(self, n, rr_stats=None):
        items = self.sample(n)
        xs, ms, rrs, tg = [], [], [], []
        for r, e in items:
            rows = np.arange(e - self.K + 1, e + 1)
            x, m = self.store.windows(r, rows)
            xs.append(x), ms.append(m), tg.append(self.store.targets(r, rows))
            rrs.append(self.store.rr_input(r, rows, rr_stats) if rr_stats is not None else
                       np.zeros((self.K, 2 * len(W.RR_FEATURES) + 1), np.float32))
        b = {"x": torch.from_numpy(np.stack(xs)), "mask": torch.from_numpy(np.stack(ms)),
             "rr": torch.from_numpy(np.stack(rrs))}
        for k in ("r", "q_on", "q_off"):
            b[k] = torch.from_numpy(np.stack([t[k] for t in tg]))
        # Eq. (16) weight w_t: ignored reference samples carry no weight, so a window counts by its valid share
        b["w"] = torch.from_numpy(np.stack([t["label_frac"] for t in tg]))
        cls = np.stack([t["cls"] for t in tg])
        bnd = np.stack([t["boundary"] for t in tg])
        stable = np.zeros_like(cls, dtype=np.float32)
        stable[:, 1:] = ((cls[:, 1:] == cls[:, :-1]) & (cls[:, 1:] != 1) & ~bnd[:, 1:]).astype(np.float32)
        b["stable"] = torch.from_numpy(stable)
        return b
