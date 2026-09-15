"""Stages J-L: subject-disjoint nested CV (Sec. 5.10), baselines (5.11), ablations and falsification (5.12),
decoder tuning and validation selection (Sec. 8), prespecified go/no-go evaluation (Sec. 9)."""
import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.decode.calibration import apply_temperature, fit_temperature
from src.decode.decoder import decode_stream
from src.metrics import evaluation as E
from src.models import train as T
from src.preprocess.loader import RecordStore
from src.utils import ROOT, cfg_set, config_hash, result_meta, save_json, save_pickle, save_torch

# ------------------------------------------------------------------------------------------ methods
# network variants: config overrides applied on top of the fold-selected configuration
NETWORKS = {
    "rr_rule": {"_kind": "rr", "rr.enabled": True},
    "cnn": {"model.temporal": "none", "model.transition_heads": False,
            "loss.lambda_tr": 0, "loss.lambda_B": 0, "loss.lambda_T": 0, "loss.lambda_S": 0},
    "cnn_gru": {"model.transition_heads": False,
                "loss.lambda_tr": 0, "loss.lambda_B": 0, "loss.lambda_T": 0, "loss.lambda_S": 0},
    "beat_af": {},
    "no_transition": {"model.transition_heads": False, "loss.lambda_tr": 0},
    "no_burden": {"loss.lambda_B": 0},
    "no_topology": {"loss.lambda_T": 0},
    "no_smooth": {"loss.lambda_S": 0},
    "rr_only": {"model.use_ecg": False, "rr.enabled": True},
    "fused": {"rr.enabled": True},
    "fused_oracle_rpeaks": {"rr.enabled": True, "_peak_key": "ref_beats"},
    "one_lead": {"model.leads": [0]},
    "bigru_noncausal": {"model.bidirectional": True},
}

# method = network + decoder family. Decoders are tuned on inner-validation probability streams only.
METHODS = {
    # Sec. 5.11 baselines
    "RR-rule": ("rr_rule", "threshold"),
    "Independent CNN": ("cnn", "threshold"),
    "CNN-GRU state": ("cnn_gru", "threshold"),
    "Median filter": ("cnn_gru", "median"),
    "Ordinary hysteresis": ("cnn_gru", "hysteresis"),
    "BEAT-AF": ("beat_af", "state"),
    # Sec. 5.12 ablations
    "State loss only": ("cnn_gru", "state"),
    "No transition": ("no_transition", "state"),
    "No burden": ("no_burden", "state"),
    "No topology": ("no_topology", "state"),
    "No smoothness": ("no_smooth", "state"),
    "No decoder": ("beat_af", "threshold"),
    "RR only": ("rr_only", "state"),
    "Morphology only": ("beat_af", "state"),
    "Fused": ("fused", "state"),
    "Fused, oracle R peaks": ("fused_oracle_rpeaks", "state"),
    "One lead": ("one_lead", "state"),
    "Bi-GRU (non-causal)": ("bigru_noncausal", "state"),
}
BASELINES = ["RR-rule", "Independent CNN", "CNN-GRU state", "Median filter", "Ordinary hysteresis"]
CAUSAL_BASELINES = BASELINES
ABLATIONS = ["BEAT-AF", "State loss only", "No transition", "No burden", "No topology", "No smoothness", "No decoder",
             "RR only", "Morphology only", "Fused", "Fused, oracle R peaks", "One lead", "Bi-GRU (non-causal)"]


def network_cfg(cfg, net):
    c = copy.deepcopy(cfg)
    for k, v in NETWORKS[net].items():
        if not k.startswith("_"):
            c = cfg_set(c, k, v)
    if c["loss"]["lambda_tr"] == 0:
        c["model"]["transition_heads"] = False
    return c


def peak_key(net):
    return NETWORKS[net].get("_peak_key", "rpeaks")


# ------------------------------------------------------------------------------------------ splits
def make_splits(man, cfg, seed=0):
    """Five outer folds, one record = one subject group, stratified by AF-burden and episode-count quartiles.
    Inner group-disjoint folds are built from each outer-training set."""
    d = man[(man.dataset == "ltafdb") & man.has_waveform].copy()
    rng = np.random.default_rng(seed)
    qb = pd.qcut(d.af_burden.rank(method="first"), 4, labels=False)
    qe = pd.qcut(d.episode_count.rank(method="first"), 4, labels=False)
    d["stratum"] = qb * 4 + qe
    k = cfg["cv"]["outer_folds"]
    fold = {}
    offset = 0
    for _, g in d.groupby("stratum"):
        recs = list(g.record)
        rng.shuffle(recs)
        for i, r in enumerate(recs):
            fold[r] = (i + offset) % k
        offset += len(recs)
    splits = []
    for f in range(k):
        test = sorted(r for r, v in fold.items() if v == f)
        train = sorted(r for r, v in fold.items() if v != f)
        tr = d[d.record.isin(train)]
        ki = cfg["cv"]["inner_folds"]
        inner_assign = {}
        off = 0
        for _, g in tr.groupby("stratum"):
            recs = list(g.record)
            rng.shuffle(recs)
            for i, r in enumerate(recs):
                inner_assign[r] = (i + off) % ki
            off += len(recs)
        inner = [{"train": sorted(r for r, v in inner_assign.items() if v != j),
                  "val": sorted(r for r, v in inner_assign.items() if v == j)} for j in range(ki)]
        splits.append({"fold": f, "train": train, "test": test, "inner": inner})
    return splits


def check_disjoint(splits):
    for s in splits:
        assert not set(s["train"]) & set(s["test"])
        for i in s["inner"]:
            assert not set(i["train"]) & set(i["val"])
            assert set(i["train"]) | set(i["val"]) == set(s["train"])
    tests = [r for s in splits for r in s["test"]]
    assert len(tests) == len(set(tests))
    return True


# ------------------------------------------------------------------------------------------ decoding
def calibrate(streams, Tcal):
    s = streams.copy()
    s["p_cal"] = apply_temperature(s.logit.fillna(0).to_numpy(), Tcal)
    s["p_on"] = 1 / (1 + np.exp(-s.logit_on))
    s["p_off"] = 1 / (1 + np.exp(-s.logit_off))
    return s


def fit_calibration(streams):
    v = streams[streams.valid]
    return fit_temperature(v.logit.to_numpy(), v.r.to_numpy())


class EvalContext:
    """Per-record reference tables and 1-s grids for a RecordStore."""

    def __init__(self, store, cfg, invalid_frac=None):
        fr = cfg["windows"]["invalid_channel_frac"] if invalid_frac is None else invalid_frac
        self.cfg = cfg
        self.tabs = {r: store.meta[r]["intervals"] for r in store.records}
        self.grids = {r: E.record_grid(store.meta[r], cfg["signal"]["target_fs"], cfg["evaluation"]["burden_grid_s"], fr)
                      for r in store.records}


def evaluate_streams(streams, spec, ctx, eta=None, min_dur=None, positive=("afib",), return_episodes=False):
    E._require_stream(streams)
    rows, eps = [], {}
    for rec, g in streams.groupby("record", sort=False):
        pred, z = decode_stream(g, spec)
        eps[rec] = pred
        rows.append(E.evaluate_record(rec, pred, z, g, ctx.tabs[rec], ctx.grids[rec], ctx.cfg, eta, min_dur, positive))
    per = pd.DataFrame(rows)
    return (per, eps) if return_episodes else per


def default_spec(kind, cfg):
    dc = cfg["decoder"]
    if kind == "state":
        return {"kind": "state", **{k: dc[k] for k in ("alpha", "beta", "theta_on", "theta_off", "K_on", "K_off", "D_min_s", "G_merge_s")}}
    if kind == "threshold":
        return {"kind": "threshold", "threshold": 0.5}
    if kind == "median":
        return {"kind": "median", "k": 5, "threshold": 0.5}
    if kind == "hysteresis":
        return {"kind": "hysteresis", "theta_on": 0.7, "theta_off": 0.3}


def decoder_grid(kind, cfg):
    s = cfg["search"]
    if kind == "state":
        return s["decoder_grid"]
    if kind == "threshold":
        return {"threshold": s["threshold_grid"]}
    if kind == "median":
        return {"k": s["median_filter_decisions"], "threshold": s["threshold_grid"]}
    if kind == "hysteresis":
        return {"theta_on": s["threshold_grid"], "theta_off": s["threshold_grid"]}


def selection_key_sort(cands, cfg):
    """Sec. 8.4 lexicographic rule. cands: list of dicts with 'pooled' and 'n_params'. Returns best candidate."""
    sc = cfg["selection"]
    ok = [c for c in cands if np.nan_to_num(c["pooled"]["sens_long"], nan=1.0) >= sc["min_sens_long"]]
    if not ok:  # nothing satisfies the constraint: keep the configurations closest to it
        best_sens = max(np.nan_to_num(c["pooled"]["sens_long"]) for c in cands)
        ok = [c for c in cands if np.nan_to_num(c["pooled"]["sens_long"]) == best_sens]
    fe_min = min(c["pooled"]["fe24"] for c in ok)
    ok = [c for c in ok if c["pooled"]["fe24"] - fe_min < sc["fe24_tie"]]
    b_min = min(c["pooled"]["burden_mae_pp"] for c in ok)
    ok = [c for c in ok if c["pooled"]["burden_mae_pp"] - b_min < sc["burden_tie_pp"]]
    f_min = min(c["pooled"]["fragmentation"] for c in ok)
    ok = [c for c in ok if c["pooled"]["fragmentation"] == f_min]
    return min(ok, key=lambda c: c.get("n_params", 0))


def tune_decoder(streams_cal, kind, ctx, cfg):
    """Frozen network: coordinate search over the decoder grid on validation probability sequences only."""
    spec = default_spec(kind, cfg)
    grid = decoder_grid(kind, cfg)
    cycles = cfg["decoder"]["tuning_cycles"] if kind == "state" else 1
    cache = {}

    def score(sp):
        key = json.dumps(sp, sort_keys=True)
        if key not in cache:
            cache[key] = {"spec": sp, "pooled": E.pooled_metrics(evaluate_streams(streams_cal, sp, ctx))}
        return cache[key]

    if kind in ("median", "hysteresis", "threshold"):   # small grids: exhaustive
        keys = list(grid)
        cands = [score(dict(spec, **dict(zip(keys, vals)))) for vals in itertools.product(*grid.values())]
        if kind == "hysteresis":
            cands = [c for c in cands if c["spec"]["theta_off"] <= c["spec"]["theta_on"]]
        return selection_key_sort(cands, cfg)
    best = score(spec)
    for _ in range(cycles):
        for param, values in grid.items():
            cands = [score(dict(best["spec"], **{param: v})) for v in values]
            best = selection_key_sort(cands + [best], cfg)
    return best


# ------------------------------------------------------------------------------------------ training units
class Stores:
    """Caches RecordStores by (db, records, window/target/rr config, peak key, invalid fraction)."""

    def __init__(self):
        self.cache = {}

    def get(self, cfg, db, records, peaks="rpeaks", invalid_frac=None):
        key = json.dumps([db, sorted(records), cfg["windows"], cfg["targets"], cfg["rr"]["enabled"], peaks, invalid_frac], sort_keys=True)
        if key not in self.cache:
            if len(self.cache) > 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = RecordStore(cfg, db, records, peak_key=peaks, invalid_frac=invalid_frac)
        return self.cache[key]


def fit_network(cfg, net, stores, train_recs, val_recs=None, seed=0, epochs=None, log=print, ckpt_dir=None):
    c = network_cfg(cfg, net)
    pk = peak_key(net)
    tr = stores.get(c, "ltafdb", train_recs, pk)
    va = stores.get(c, "ltafdb", val_recs, pk) if val_recs else None
    if NETWORKS[net].get("_kind") == "rr":
        model = T.train_rr_baseline(tr, seed)
        return model, pd.DataFrame(), 0, c
    model, hist, best_epoch = T.train_model(c, tr, va, seed=seed, epochs=epochs, log=log, ckpt_dir=ckpt_dir)
    return model, hist, best_epoch, c


def _clear(d):
    import shutil
    shutil.rmtree(d, ignore_errors=True)


def predict(model, net, c, stores, db, records, permute_block_s=None, invalid_frac=None, seed=0):
    st = stores.get(c, db, records, peak_key(net), invalid_frac)
    if NETWORKS[net].get("_kind") == "rr":
        return T.predict_rr_baseline(model, st)
    return T.predict_streams(model, st, c, permute_block_s=permute_block_s, seed=seed)


def n_params(model):
    return T.n_parameters(model) if isinstance(model, torch.nn.Module) else 0


# ------------------------------------------------------------------------------------------ inner search
def inner_group_search(cfg, split, stores, log=print):
    """Staged one-parameter-at-a-time search over Table 2 following the Sec. 8.2 tuning order.
    Each candidate: train on inner-train (early stopping on inner-val), calibrate and tune the decoder on inner-val,
    score with the Sec. 8.4 rule. Returns the selected configuration and the search log."""
    if not cfg["search"]["enabled"]:
        return cfg, []
    best_cfg, logs = copy.deepcopy(cfg), []
    inner = split["inner"][: cfg["cv"]["inner_folds_used"]]
    for stage in cfg["search"]["stages"]:
        stage_cfg = copy.deepcopy(best_cfg)
        for lam in stage["loss_off"]:
            stage_cfg["loss"][lam] = 0
        incumbent = None
        for param, values in stage["params"].items():
            cands = []
            for v in values:
                c = cfg_set(stage_cfg, param, v)
                pooled, npar = _inner_score(c, inner, stores, log, split["fold"])
                cand = {"cfg": c, "pooled": pooled, "n_params": npar, "stage": stage["name"], "param": param, "value": v}
                logs.append({k: cand[k] for k in ("stage", "param", "value", "n_params")} | pooled)
                cands.append(cand)
                log(f"[search fold {split['fold']}] {stage['name']} {param}={v}: fe24={pooled['fe24']:.3f} "
                    f"burden={pooled['burden_mae_pp']:.2f} frag={pooled['fragmentation']:.3f} sens_long={pooled['sens_long']:.3f}")
            incumbent = selection_key_sort(cands, cfg)
            stage_cfg = incumbent["cfg"]
        # keep stage values but restore losses that later stages switch on
        for lam in stage["loss_off"]:
            stage_cfg["loss"][lam] = best_cfg["loss"][lam]
        best_cfg = stage_cfg
        best_cfg["_inner_pooled"] = incumbent["pooled"]
    return best_cfg, logs


def _inner_score(c, inner, stores, log, fold):
    """Score one search candidate. The result is cached on disk (keyed by configuration hash) and its training
    checkpoints allow resuming, so an interrupted search restarts at the unfinished candidate and epoch."""
    cache = ROOT / c["paths"]["results"] / "folds" / "search_cache" / f"fold{fold}" / config_hash(c)
    if (cache / "score.pkl").exists():
        return pd.read_pickle(cache / "score.pkl")
    rows, npar = [], 0
    for i, sp in enumerate(inner):
        model, hist, best_epoch, cc = fit_network(c, "beat_af", stores, sp["train"], sp["val"], seed=c["train"]["seed"],
                                                  log=lambda *_: None, ckpt_dir=cache / f"ckpt_inner{i}")
        npar = n_params(model)
        vs = predict(model, "beat_af", cc, stores, "ltafdb", sp["val"])
        Tc = fit_calibration(vs)
        ctx = EvalContext(stores.get(cc, "ltafdb", sp["val"]), cc)
        best = tune_decoder(calibrate(vs, Tc), "state", ctx, cc)
        rows.append(evaluate_streams(calibrate(vs, Tc), best["spec"], ctx))
        del model
        torch.cuda.empty_cache()
    result = (E.pooled_metrics(pd.concat(rows)), npar)
    save_pickle(result, cache / "score.pkl")
    for i in range(len(inner)):
        _clear(cache / f"ckpt_inner{i}")
    return result


# ------------------------------------------------------------------------------------------ outer folds
def fold_dir(cfg, net, fold, seed):
    d = ROOT / cfg["paths"]["results"] / "folds" / net / f"fold{fold}_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_outer_fold(cfg, split, net, stores, seed, manifest_hash, log=print, overwrite=False):
    """One outer fold for one network and seed:
    inner-train fit with early stopping on inner-val -> calibration + decoder tuning on inner-val streams ->
    refit on all outer-training records for the selected number of epochs -> continuous test streams saved
    before any post-processing."""
    d = fold_dir(cfg, net, split["fold"], seed)
    if (d / "done.json").exists() and not overwrite:
        return json.load(open(d / "done.json"))
    sp = split["inner"][0]
    c = network_cfg(cfg, net)
    # phase 1 (resumable): inner fit, calibration and decoder tuning on inner-validation streams
    if (d / "inner_done.json").exists():
        inner = json.load(open(d / "inner_done.json"))
    else:
        model, hist, best_epoch, c = fit_network(cfg, net, stores, sp["train"], sp["val"], seed=seed, log=log,
                                                 ckpt_dir=d / "ckpt_inner")
        hist.to_csv(d / "inner_history.csv", index=False)
        vs = predict(model, net, c, stores, "ltafdb", sp["val"])
        Tc = fit_calibration(vs)
        save_pickle(vs, d / "inner_val_streams.pkl")
        ctx = EvalContext(stores.get(c, "ltafdb", sp["val"], peak_key(net)), c)
        specs = {method: tune_decoder(calibrate(vs, Tc), kind, ctx, c)["spec"]
                 for method, (mnet, kind) in METHODS.items() if mnet == net}
        inner = {"T_cal": Tc, "best_epoch": best_epoch, "decoder_specs": specs,
                 "diagnostics": T.diagnose(hist) if len(hist) else []}
        save_json(inner, d / "inner_done.json")
        _clear(d / "ckpt_inner")
        del model
        torch.cuda.empty_cache()
    # phase 2 (resumable): refit on all outer-training records, then continuous test streams
    model, hist2, _, c = fit_network(cfg, net, stores, split["train"], None, seed=seed,
                                     epochs=max(inner["best_epoch"], 1), log=log, ckpt_dir=d / "ckpt_refit")
    hist2.to_csv(d / "refit_history.csv", index=False)
    ckpt = d / "model.pt"
    if isinstance(model, torch.nn.Module):
        save_torch({"state_dict": model.state_dict(), "rr_stats": model.rr_stats, "cfg": c}, ckpt)
    else:
        save_pickle(model, ckpt)
    ts = predict(model, net, c, stores, "ltafdb", split["test"])
    save_pickle(ts, d / "test_streams.pkl")
    done = inner | {"net": net, "n_params": n_params(model), "cfg": c,
                    "meta": result_meta(c, split["fold"], seed, ckpt, manifest_hash)}
    save_json(done, d / "done.json")
    _clear(d / "ckpt_refit")
    del model
    torch.cuda.empty_cache()
    return done


def load_fold_model(cfg, net, fold, seed):
    d = fold_dir(cfg, net, fold, seed)
    done = json.load(open(d / "done.json"))
    c = done["cfg"]
    if NETWORKS[net].get("_kind") == "rr":
        return pd.read_pickle(d / "model.pt"), c, done
    ck = torch.load(d / "model.pt", map_location=T.DEVICE, weights_only=False)
    model = T.BeatAF(c, T.RR_DIM).to(T.DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.rr_stats = ck["rr_stats"]
    return model, c, done


def oof_results(cfg, splits, method, stores, seed, eta=None, min_dur=None, spec_override=None, invalid_frac=None):
    """Calibrate and decode out-of-fold streams with each fold's own locked settings; per-record rows."""
    net, kind = METHODS[method]
    rows, streams_all, eps_all = [], [], {}
    for sp in splits:
        d = fold_dir(cfg, net, sp["fold"], seed)
        done = json.load(open(d / "done.json"))
        c = done["cfg"]
        if invalid_frac is None:
            ts = pd.read_pickle(d / "test_streams.pkl")
        else:
            model, c, _ = load_fold_model(cfg, net, sp["fold"], seed)
            ts = predict(model, net, c, stores, "ltafdb", sp["test"], invalid_frac=invalid_frac)
        cs = calibrate(ts, done["T_cal"])
        spec = dict(done["decoder_specs"][method], **(spec_override or {}))
        ctx = EvalContext(stores.get(c, "ltafdb", sp["test"], peak_key(net), invalid_frac), c, invalid_frac)
        per, eps = evaluate_streams(cs, spec, ctx, eta, min_dur, return_episodes=True)
        per["fold"] = sp["fold"]
        rows.append(per)
        streams_all.append(cs.assign(fold=sp["fold"]))
        eps_all.update(eps)
    return pd.concat(rows, ignore_index=True), pd.concat(streams_all, ignore_index=True), eps_all


# ------------------------------------------------------------------------------------------ falsification
def temporal_permutation_test(cfg, splits, method, stores, seed):
    net, _ = METHODS[method]
    rows = []
    for sp in splits:
        model, c, done = load_fold_model(cfg, net, sp["fold"], seed)
        ts = predict(model, net, c, stores, "ltafdb", sp["test"], permute_block_s=cfg["evaluation"]["permutation_block_s"], seed=seed)
        ctx = EvalContext(stores.get(c, "ltafdb", sp["test"], peak_key(net)), c)
        rows.append(evaluate_streams(calibrate(ts, done["T_cal"]), done["decoder_specs"][method], ctx))
        del model
        torch.cuda.empty_cache()
    return pd.concat(rows, ignore_index=True)


def matched_f1_demo(cfg, splits, method_a, method_b, stores, seed):
    """Metric-disagreement demonstration: thresholds chosen on inner-validation streams so that both methods reach
    closely matched window F1; episode metrics are then compared on the outer test streams."""
    out = {method_a: [], method_b: []}
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    for sp in splits:
        info = {}
        for m in (method_a, method_b):
            net, _ = METHODS[m]
            d = fold_dir(cfg, net, sp["fold"], seed)
            done = json.load(open(d / "done.json"))
            vs = calibrate(pd.read_pickle(d / "inner_val_streams.pkl"), done["T_cal"])
            f1 = np.array([E.f1_at(vs, t, cfg) for t in grid])
            info[m] = (done, d, f1)
        target = min(info[m][2].max() for m in info)
        for m, (done, d, f1) in info.items():
            thr = float(grid[np.argmin(np.abs(f1 - target))])
            net, kind = METHODS[m]
            c = done["cfg"]
            ts = calibrate(pd.read_pickle(d / "test_streams.pkl"), done["T_cal"])
            if kind == "state":
                spec = dict(done["decoder_specs"][m], theta_on=thr, theta_off=1 - thr)
            else:
                spec = dict(done["decoder_specs"][m], threshold=thr)
            ctx = EvalContext(stores.get(c, "ltafdb", sp["test"], peak_key(net)), c)
            per = evaluate_streams(ts, spec, ctx)
            per["fold"], per["threshold"] = sp["fold"], thr
            per["window_f1_test"] = E.f1_at(ts, thr, cfg)
            per["window_f1_val_target"] = target
            out[m].append(per)
    return {m: pd.concat(v, ignore_index=True) for m, v in out.items()}


# ------------------------------------------------------------------------------------------ final + external
def lock_final(cfg, splits, fold_cfgs, stores, method="BEAT-AF", seed=0):
    """Select the final configuration from the nested results with the Sec. 8.4 rule (applied to each fold winner's
    inner-validation metrics) and lock calibration/decoder settings fitted on pooled out-of-fold LTAFDB streams."""
    cands = [{"cfg": fc, "pooled": fc["_inner_pooled"], "n_params": 0} for fc in fold_cfgs if "_inner_pooled" in fc] \
        or [{"cfg": fold_cfgs[0], "pooled": None, "n_params": 0}]
    final_cfg = selection_key_sort(cands, cfg)["cfg"] if cands[0]["pooled"] is not None else cands[0]["cfg"]
    locked = {"config": final_cfg, "methods": {}}
    for m in [method] + [b for b in BASELINES]:
        net, kind = METHODS[m]
        epochs, raw = [], []
        for sp in splits:
            d = fold_dir(cfg, net, sp["fold"], seed)
            done = json.load(open(d / "done.json"))
            epochs.append(done["best_epoch"])
            raw.append(pd.read_pickle(d / "test_streams.pkl"))
        raw = pd.concat(raw, ignore_index=True)
        Tc = fit_calibration(raw)
        c = network_cfg(final_cfg, net)
        all_recs = sorted({r for sp in splits for r in sp["test"]})
        ctx = EvalContext(stores.get(c, "ltafdb", all_recs, peak_key(net)), c)
        best = tune_decoder(calibrate(raw, Tc), kind, ctx, c)
        locked["methods"][m] = {"net": net, "T_cal": Tc, "epochs": int(np.median(epochs)) or 1, "decoder_spec": best["spec"]}
    locked["config_hash"] = config_hash(final_cfg)
    path = ROOT / cfg["paths"]["results"] / "locked_configuration.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists: the configuration is locked. Delete it only if external data were never evaluated.")
    save_json(locked, path)
    return locked


def fit_final_and_evaluate_external(cfg, locked, stores, man, manifest_hash, seeds, log=print):
    """Retrain on all LTAFDB with locked settings, then evaluate AFDB and NSRDB exactly once."""
    out_dir = ROOT / cfg["paths"]["results"] / "external"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_recs = sorted(man[(man.dataset == "ltafdb") & man.has_waveform].record)
    ext = {db: sorted(man[(man.dataset == db) & man.has_waveform].record) for db in ("afdb", "nsrdb")}
    trained = {}
    for m, info in locked["methods"].items():
        net = info["net"]
        for seed in (seeds if m == "BEAT-AF" else seeds[:1]):
            f = out_dir / f"{net}_seed{seed}_{{db}}_streams.pkl"
            if all(Path(str(f).format(db=db)).exists() for db in ext):
                continue   # evaluated once already: never recompute
            key = (net, seed)
            if key not in trained:
                ck = out_dir / f"{net}_seed{seed}_model.pt"
                c = network_cfg(locked["config"], net)
                if ck.exists() and NETWORKS[net].get("_kind") != "rr":     # trained before an interruption
                    st = torch.load(ck, map_location=T.DEVICE, weights_only=False)
                    model = T.BeatAF(st["cfg"], T.RR_DIM).to(T.DEVICE)
                    model.load_state_dict(st["state_dict"])
                    model.rr_stats, c = st["rr_stats"], st["cfg"]
                elif ck.exists():
                    model = pd.read_pickle(ck)
                else:
                    model, hist, _, c = fit_network(locked["config"], net, stores, all_recs, None, seed=seed,
                                                    epochs=info["epochs"], log=log, ckpt_dir=out_dir / f"{net}_seed{seed}_ckpt")
                    if isinstance(model, torch.nn.Module):
                        save_torch({"state_dict": model.state_dict(), "rr_stats": model.rr_stats, "cfg": c}, ck)
                    else:
                        save_pickle(model, ck)
                    _clear(out_dir / f"{net}_seed{seed}_ckpt")
                trained[key] = (model, c, ck)
            model, c, ck = trained[key]
            for db, recs in ext.items():
                if Path(str(f).format(db=db)).exists():
                    continue
                s = predict(model, net, c, stores, db, recs)
                save_pickle(s, str(f).format(db=db))
                save_json(result_meta(c, "final", seed, ck, manifest_hash), str(f).format(db=db).replace(".pkl", "_meta.json"))
    return out_dir


def external_results(cfg, locked, stores, man, method, seed, db, eta=None, min_dur=None, positive=("afib",), spec_override=None):
    info = locked["methods"][method]
    net = info["net"]
    c = network_cfg(locked["config"], net)
    s = pd.read_pickle(ROOT / cfg["paths"]["results"] / "external" / f"{net}_seed{seed}_{db}_streams.pkl")
    s = calibrate(s, info["T_cal"])
    recs = sorted(s.record.unique())
    ctx = EvalContext(stores.get(c, db, recs, peak_key(net)), c)
    per, eps = evaluate_streams(s, dict(info["decoder_spec"], **(spec_override or {})), ctx, eta, min_dur, positive, return_episodes=True)
    return per, s, eps


# ------------------------------------------------------------------------------------------ go / no-go (Sec. 9)
def rel_reduction(base, new):
    return (base - new) / base if base and np.isfinite(base) and base > 0 else np.nan


def go_no_go(cfg, internal, external, nsrdb_fe24, strongest_baseline, paired_ci):
    g = cfg["go_no_go"]
    b, p = internal[strongest_baseline], internal["BEAT-AF"]
    be, pe = external[strongest_baseline], external["BEAT-AF"]
    cnn_gru_i, cnn_gru_e = internal["CNN-GRU state"], external["CNN-GRU state"]
    rows = [
        ("Window discrimination preservation", cnn_gru_i["auroc"] - p["auroc"] <= g["auroc_drop_internal"],
         cnn_gru_e["auroc"] - pe["auroc"] <= g["auroc_drop_external"]),
        ("Episode sensitivity, episodes >= 2 min", p["sens_long"] >= g["sens_long_internal"], pe["sens_long"] >= g["sens_long_external"]),
        ("False episodes per 24 h", p["fe24"] <= g["fe24_internal"] and rel_reduction(b["fe24"], p["fe24"]) >= g["fe24_rel_reduction_internal"],
         pe["fe24"] <= g["fe24_external"] and pe["fe24"] < be["fe24"]),
        ("Fragmentation index", rel_reduction(b["fragmentation"], p["fragmentation"]) >= g["frag_rel_reduction_internal"],
         rel_reduction(be["fragmentation"], pe["fragmentation"]) >= g["frag_rel_reduction_external"]),
        ("AF burden MAE", p["burden_mae_pp"] <= g["burden_mae_internal"] and rel_reduction(b["burden_mae_pp"], p["burden_mae_pp"]) >= g["burden_rel_reduction_internal"],
         pe["burden_mae_pp"] <= g["burden_mae_external"] and pe["burden_mae_pp"] < be["burden_mae_pp"]),
        ("Boundary localization", max(p["onset_mae_s"], p["offset_mae_s"]) <= g["boundary_mae_internal_s"],
         max(pe["onset_mae_s"], pe["offset_mae_s"]) <= g["boundary_mae_external_s"]),
        ("NSRDB false-alarm stress test", None, nsrdb_fe24[0] <= g["nsrdb_median_fe24"]),
    ]
    sig = sum(1 for k in ("burden_mae_pp", "fe24", "fragmentation") if paired_ci[k][2] < 0)
    ext_dir = sum([pe["burden_mae_pp"] < be["burden_mae_pp"], pe["fe24"] < be["fe24"], pe["fragmentation"] < be["fragmentation"]])
    rows.append(("Statistical support", sig >= 2, ext_dir >= 2))
    table = pd.DataFrame(rows, columns=["outcome", "internal_met", "external_met"])
    safety = table.iloc[[0, 1, 5]]
    safety_ok = bool(safety.internal_met.all() and safety.external_met.all())
    if safety_ok and sig >= 2 and ext_dir >= 2:
        decision = "Strong support"
    elif sig >= 1 or (p["fe24"] < b["fe24"] or p["fragmentation"] < b["fragmentation"] or p["burden_mae_pp"] < b["burden_mae_pp"]):
        decision = "Partial support"
    else:
        decision = "Novelty not supported"
    return table, decision
