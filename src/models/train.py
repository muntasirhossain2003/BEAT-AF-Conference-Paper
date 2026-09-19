"""Training with per-epoch diagnostics (Sec. 8.5) and causal streaming inference producing PredictionStreams."""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.decode.decoder import decode_stream
from src.losses.joint import joint_loss, state_loss
from src.metrics import evaluation as E
from src.models.network import BeatAF
from src.preprocess import windows as W
from src.preprocess.loader import BalancedChunkSampler
from src.utils import save_torch, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RR_DIM = 2 * len(W.RR_FEATURES) + 1


def _to(b):
    return {k: v.to(DEVICE, non_blocking=True) for k, v in b.items()}


def component_grad_norms(model, parts, lam):
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for k, v in parts.items():
        g = torch.autograd.grad(lam[k] * v, params, retain_graph=True, allow_unused=True)
        out[k] = float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))
    return out


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def train_model(cfg, store, val_store=None, seed=0, epochs=None, log=print, ckpt_dir=None):
    """Train on store's records. With val_store: early stopping on validation state loss (inner validation only).
    Without: train for exactly `epochs` epochs (refit on all outer-training records).
    ckpt_dir: a full training state (model, optimizer, RNGs, history, best weights) is saved after every epoch and
    training resumes from it after an interruption."""
    tc = cfg["train"]
    set_seed(seed, tc["deterministic"])
    model = BeatAF(cfg, RR_DIM).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    rr_stats = store.fit_rr() if cfg["rr"]["enabled"] else None
    sampler = BalancedChunkSampler(store, cfg["windows"]["K"], seed)
    max_epochs = epochs if epochs is not None else tc["max_epochs"]
    # Batch size is not part of the blueprint. It is scaled so that batch x K x L (and therefore GPU
    # memory) stays at the reference setting: a 60-s window with K = 24 must not exhaust the device.
    ref = tc["batch_ref_window_product_s"]
    batch = max(4, int(round(tc["batch_chunks"] * min(1.0, ref / (cfg["windows"]["K"] * cfg["windows"]["L_s"])))))
    infer_windows = max(64, int(round(tc["infer_batch_windows"] * min(1.0, 30.0 / cfg["windows"]["L_s"]))))
    cfg = dict(cfg, train=dict(tc, infer_batch_windows=infer_windows))
    val_ctx = validation_eval_context(cfg, val_store) if val_store is not None else None
    history, best, best_state, bad, start = [], None, None, 0, 1
    state_file = Path(ckpt_dir) / "train_state.pt" if ckpt_dir else None
    if state_file is not None and state_file.exists():
        st = torch.load(state_file, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sampler.rng.bit_generator.state = st["sampler_rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        if torch.cuda.is_available() and st["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda_rng"]])
        history, best, best_state, bad, start = st["history"], st["best"], st["best_state"], st["bad"], st["epoch"] + 1
        log(f"resumed from epoch {st['epoch']}")
    for epoch in range(start, max_epochs + 1):
        if val_store is not None and bad >= tc["patience"] and epoch > tc["min_epochs"]:
            break
        model.train()
        t0, sums, gn = time.time(), {}, {}
        for step in range(tc["steps_per_epoch"]):
            b = _to(sampler.batch(batch, rr_stats))
            out = model(b["x"], b["mask"], b["rr"])
            loss, parts, lam = joint_loss(out, b, cfg["loss"])
            if step == tc["steps_per_epoch"] - 1:   # Sec. 8.5 logs gradient norms per epoch
                for k, v in component_grad_norms(model, parts, lam).items():
                    gn.setdefault(k, []).append(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v)
        rec = {"epoch": epoch, "seconds": time.time() - t0}
        rec |= {f"loss_{k}": v / tc["steps_per_epoch"] for k, v in sums.items()}
        rec |= {f"gradnorm_{k}": float(np.mean(v)) for k, v in gn.items()}
        if val_store is not None:
            streams = predict_streams(model, val_store, cfg, rr_stats)
            rec |= stream_diagnostics(streams)
            # the epoch is selected with the Sec. 8.4 validation rule, on decoded validation episodes
            pooled = validation_episode_metrics(streams, cfg, val_ctx)
            rec |= {f"val_{k}": pooled[k] for k in ("episode_sensitivity", "sens_long", "fe24", "fragmentation", "burden_mae_pp")}
            cand = {"pooled": pooled, "epoch": epoch}
            if best is None or E.selection_best([best, cand], cfg["selection"]) is cand:
                best, bad = cand, 0
                best_state = copy.deepcopy(model.state_dict())
                rec["best"] = True
            else:
                bad += 1
        history.append(rec)
        log({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
        if state_file is not None:
            save_torch({"model": model.state_dict(), "opt": opt.state_dict(), "sampler_rng": sampler.rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        "history": history, "best": best, "best_state": best_state, "bad": bad, "epoch": epoch}, state_file)
    hist = pd.DataFrame(history)
    best_epoch = int(hist.loc[hist.get("best", pd.Series(dtype=bool)).fillna(False).astype(bool), "epoch"].max()) \
        if val_store is not None else max_epochs
    if best_state is not None:
        model.load_state_dict(best_state)
    model.rr_stats = rr_stats
    return model, hist, best_epoch


def validation_eval_context(cfg, val_store):
    """Reference tables and 1-s grids of the validation records, for epoch-level episode metrics."""
    fs, gs = cfg["signal"]["target_fs"], cfg["evaluation"]["burden_grid_s"]
    fr = cfg["windows"]["invalid_channel_frac"]
    return {r: (val_store.meta[r]["intervals"], E.record_grid(val_store.meta[r], fs, gs, fr)) for r in val_store.records}


def validation_episode_metrics(streams, cfg, ctx):
    """Decode the validation streams with the configured decoder and pool the Sec. 6 episode metrics."""
    spec = {"kind": "state", **{k: cfg["decoder"][k] for k in
                                ("alpha", "beta", "theta_on", "theta_off", "K_on", "K_off", "D_min_s", "G_merge_s")}}
    s = streams.copy()
    s["p_cal"] = 1 / (1 + np.exp(-s.logit.fillna(0)))
    s["p_on"] = 1 / (1 + np.exp(-s.logit_on))
    s["p_off"] = 1 / (1 + np.exp(-s.logit_off))
    rows = []
    for rec, g in s.groupby("record", sort=False):
        tab, grid = ctx[rec]
        eps, z = decode_stream(g, spec)
        rows.append(E.evaluate_record(rec, eps, z, g, tab, grid, cfg))
    return E.pooled_metrics(pd.DataFrame(rows))


def stream_diagnostics(streams):
    s = streams[streams.valid]
    y = (s.r >= 0.5).astype(int)
    z = torch.tensor(s.logit.to_numpy(), dtype=torch.float32)
    out = {"val_state_loss": float(state_loss(z, torch.tensor(s.r.to_numpy(), dtype=torch.float32))),
           "val_window_auroc": roc_auc_score(y, s.logit) if y.nunique() == 2 else np.nan}
    if s.logit_on.notna().all():
        qa = np.concatenate([(s.q_on > 0).to_numpy(), (s.q_off > 0).to_numpy()])
        pa = np.concatenate([s.logit_on.to_numpy(), s.logit_off.to_numpy()])
        out["val_transition_auprc"] = average_precision_score(qa, pa) if qa.any() else np.nan
    p = 1 / (1 + np.exp(-s.logit))
    g = s.assign(p=p).groupby("record")
    out["val_burden_mae_pp"] = float(100 * (g.p.mean() - g.r.mean()).abs().mean())
    out["val_pred_transitions"] = int(g.apply(lambda d: np.abs(np.diff((d.p >= 0.5).astype(int))).sum()).sum())
    out["val_ref_transitions"] = int(g.apply(lambda d: np.abs(np.diff((d.r >= 0.5).astype(int))).sum()).sum())
    return out


def diagnose(hist):
    """Sec. 8.5 failure patterns -> list of suggested interventions."""
    last = hist.iloc[-1]
    msgs = []
    if last.get("val_window_auroc", 0) > 0.9 and last.get("val_transition_auprc", 1) < 0.05:
        msgs.append("high window AUROC with near-zero transition AUPRC: increase transition sampling or lambda_tr")
    ref = last.get("val_ref_transitions", np.nan)
    pred = last.get("val_pred_transitions", np.nan)
    if np.isfinite(ref) and ref > 0:
        if pred < 0.5 * ref:
            msgs.append("low predicted transition count: reduce lambda_S or lambda_T and inspect class weighting")
        if pred > 2 * ref:
            msgs.append("high transition count / fragmentation: increase stable-region smoothness or decoder persistence")
    return msgs


# ------------------------------------------------------------------------------------------ inference
@torch.no_grad()
def predict_streams(model, store, cfg, rr_stats=None, permute_block_s=None, seed=0):
    """Causal PredictionStream for every record: each decision uses its current window and at most K-1 previous
    windows of the same valid segment (Eq. 5). Uncalibrated logits are stored; calibration happens later.
    permute_block_s: temporal-order falsification (embeddings permuted within duration-matched blocks)."""
    model.eval()
    K = cfg["windows"]["K"]
    bs = cfg["train"]["infer_batch_windows"]
    rng = np.random.default_rng(seed)
    rr_stats = getattr(model, "rr_stats", None) if rr_stats is None else rr_stats
    frames = []
    for rec in store.records:
        idx = store.index[rec]
        n = len(idx)
        logit, lon, loff = (np.full(n, np.nan) for _ in range(3))
        rows_valid = np.flatnonzero(idx.valid.to_numpy())
        emb = {}
        for i in range(0, len(rows_valid), bs):
            rows = rows_valid[i:i + bs]
            x, m = store.windows(rec, rows)
            rr = store.rr_input(rec, rows, rr_stats) if rr_stats is not None else np.zeros((len(rows), RR_DIM), np.float32)
            e = model.embed(torch.from_numpy(x).to(DEVICE), torch.from_numpy(m).to(DEVICE), torch.from_numpy(rr).to(DEVICE))
            for r_, e_ in zip(rows, e):
                emb[r_] = e_
        seg = idx.segment.to_numpy()
        t_s = idx.t_s.to_numpy()
        for sid in np.unique(seg[seg >= 0]):
            rows = np.flatnonzero(seg == sid)
            E = torch.stack([emb[r_] for r_ in rows])
            if permute_block_s:
                blk = np.floor((t_s[rows] - t_s[rows[0]]) / permute_block_s).astype(int)
                perm = np.arange(len(rows))
                for b in np.unique(blk):
                    ii = np.flatnonzero(blk == b)
                    perm[ii] = rng.permutation(ii)
                E = E[torch.from_numpy(perm).to(DEVICE)]
            z = _temporal_sliding(model, E, K)
            logit[rows] = z[0]
            if z[1] is not None:
                lon[rows], loff[rows] = z[1], z[2]
        frames.append(pd.DataFrame({"record": rec, "t_s": t_s, "valid": idx.valid.to_numpy(), "segment": seg,
                                    "r": idx.r.to_numpy(), "q_on": idx.q_on.to_numpy(), "q_off": idx.q_off.to_numpy(),
                                    "cls": idx.cls.to_numpy(), "junc_frac": idx.junc_frac.to_numpy(),
                                    "afl_frac": idx.afl_frac.to_numpy(), "logit": logit, "logit_on": lon, "logit_off": loff}))
    return pd.concat(frames, ignore_index=True)


def _temporal_sliding(model, E, K, batch=4096):
    """Apply the temporal module with a K-window context ending at each decision (centered for the
    bidirectional non-causal upper bound)."""
    T = len(E)
    if model.temporal != "gru":
        z = model.heads(E)
        return tuple(None if v is None else v.cpu().numpy() for v in z)
    outs = [[], [], []]
    if model.bidirectional:
        half = K // 2
        pad = torch.cat([E[:1].expand(half, -1), E, E[-1:].expand(K - half - 1, -1)])
        ctx, pos = pad.unfold(0, K, 1).permute(0, 2, 1), half
    else:
        pad = torch.cat([E[:1].expand(K - 1, -1), E])  # placeholder rows for t < K-1, replaced below
        ctx, pos = pad.unfold(0, K, 1).permute(0, 2, 1), K - 1
    for i in range(0, T, batch):
        h = model.gru(ctx[i:i + batch])[0][:, pos]
        for j, v in enumerate(model.heads(h)):
            if v is not None:
                outs[j].append(v)
    res = [torch.cat(o).cpu().numpy() if o else None for o in outs]
    if not model.bidirectional and T > 0:
        # exact shorter causal context for the first K-1 decisions of a segment
        k0 = min(K - 1, T)
        h = model.gru(E[:k0].unsqueeze(0))[0][0]
        for j, v in enumerate(model.heads(h)):
            if v is not None:
                res[j][:k0] = v.cpu().numpy()
    return tuple(res)


# ------------------------------------------------------------------------------------------ RR-rule baseline
def rr_matrix(store, rows_by_rec=None):
    X, keys = [], []
    for rec in store.records:
        idx = store.index[rec]
        f = idx[W.RR_FEATURES].to_numpy()
        X.append(np.concatenate([np.nan_to_num(f), np.isnan(f).astype(float), idx.rr_mask.to_numpy()[:, None]], 1))
        keys.append(idx)
    return X, keys


def train_rr_baseline(store, seed=0):
    """RR-rule baseline (Sec. 5.11-1): logistic regression on RR irregularity/entropy features with missing masks."""
    X, keys = rr_matrix(store)
    Xa = np.concatenate([x[k.valid.to_numpy()] for x, k in zip(X, keys)])
    ya = np.concatenate([(k.r[k.valid] >= 0.5).to_numpy() for k in keys]).astype(int)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit((Xa - mu) / sd, ya)
    return {"clf": clf, "mu": mu, "sd": sd}


def predict_rr_baseline(model, store):
    X, keys = rr_matrix(store)
    frames = []
    for x, idx in zip(X, keys):
        z = model["clf"].decision_function((x - model["mu"]) / model["sd"])
        z = np.where(idx.valid.to_numpy(), z, np.nan)
        frames.append(pd.DataFrame({"record": idx.record, "t_s": idx.t_s, "valid": idx.valid, "segment": idx.segment,
                                    "r": idx.r, "q_on": idx.q_on, "q_off": idx.q_off, "cls": idx.cls,
                                    "junc_frac": idx.junc_frac, "afl_frac": idx.afl_frac, "logit": z,
                                    "logit_on": np.nan, "logit_off": np.nan}))
    return pd.concat(frames, ignore_index=True)
