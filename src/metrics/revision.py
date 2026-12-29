"""Post hoc analyses added after peer review. No network is trained: everything uses the saved streams.

1. Decoder-matched baseline: the CNN-GRU network followed by the BEAT-AF causal state decoder. Internally each fold's
   decoder was tuned on its inner-validation streams. Externally it is tuned on the pooled out-of-fold LTAFDB
   streams, exactly as `experiment.lock_final` did for the other methods; AFDB and NSRDB are never used for tuning.
2. Tolerance scoring: reference AF intervals separated by a non-AF gap shorter than a tolerance are merged before
   the 30-s minimum duration is applied. Predictions are unchanged.
3. Oracle-occupancy reference on the same folds, at the window length each fold selected.

Work is split by record over worker processes. Run from the repository root: python -m src.metrics.revision
"""
import functools
import json
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.audit.manifest import load_manifest
from src.decode.decoder import decode_stream, postprocess, runs_to_episodes
from src.metrics import evaluation as E
from src.models import experiment as X
from src.preprocess.signals import load_cached
from src.utils import ROOT, load_config, result_meta, save_json

MATCHED = "State loss only"   # network cnn_gru + decoder "state"
METHODS = ["CNN-GRU state", "Median filter", "Ordinary hysteresis", MATCHED, "BEAT-AF"]
TOLERANCES = (0, 15, 30)
CO_PRIMARY = {"burden_mae_pp": "burden_ae_pp", "fe24": "fe24_record", "fragmentation": "frag_record"}


def merge_reference_gaps(tab, tol_s):
    """Relabel non-AF runs shorter than tol_s that lie between two AF intervals. Ignored rhythms are never bridged."""
    if tol_s <= 0:
        return tab
    tab = tab.reset_index(drop=True).copy()
    af = np.flatnonzero((tab.rhythm == "afib").to_numpy())
    for i, j in zip(af[:-1], af[1:]):
        gap = tab.iloc[i + 1:j]
        if len(gap) and (gap.label == 0).all() and tab.start_s[j] - tab.end_s[i] < tol_s:
            tab.loc[i + 1:j - 1, "rhythm"] = "afib"
    return tab


COLS = ["record", "t_s", "valid", "r", "logit", "logit_on", "logit_off"]
WORKERS = 10


# ------------------------------------------------------------------------------------------ worker side
@functools.lru_cache(maxsize=None)
def base_cfg():
    return load_config(ROOT / "configs" / "beat_af.json")


@functools.lru_cache(maxsize=None)
def reference(db, rec):
    """Rhythm intervals and 1-s grid. Signals are not needed."""
    cfg = base_cfg()
    _, meta = load_cached(cfg, db, rec)
    return meta["intervals"], E.record_grid(meta, cfg["signal"]["target_fs"], cfg["evaluation"]["burden_grid_s"],
                                            cfg["windows"]["invalid_channel_frac"])


@functools.lru_cache(maxsize=12)
def record_streams(path, T_cal):
    d = X.calibrate(pd.read_pickle(path)[COLS], T_cal)
    return {r: g.reset_index(drop=True) for r, g in d.groupby("record", sort=False)}


def score(job):
    """One record, one decoder spec, several reference tolerances -> [(tolerance, row)]."""
    db, rec, path, T_cal, spec, tols = job
    g = record_streams(path, T_cal)[rec]
    tab, grid = reference(db, rec)
    if spec["kind"] == "oracle":
        valid, on = g.valid.to_numpy(bool), g.r.to_numpy() >= spec["threshold"]
        eps = postprocess(runs_to_episodes(g.t_s.to_numpy(), on, valid), spec["D_min_s"], 0.0)
        z = np.where(valid, on.astype(np.int8), -1)
    else:
        eps, z = decode_stream(g, spec)
    return [(t, E.evaluate_record(rec, eps, z, g, merge_reference_gaps(tab, t), grid, base_cfg())) for t in tols]


def boot(job):
    kind, args = job
    return compare(*args) if kind == "paired" else E.bootstrap_ci(*args)


def compare(a, b, nb, seed):
    ci = E.paired_bootstrap(a, b, nb, seed, list(CO_PRIMARY) + ["episode_sensitivity", "episode_precision", "merging"])
    p = {k: E.wilcoxon_paired(a, b, c) for k, c in CO_PRIMARY.items()}
    h = E.holm(p)
    return pd.DataFrame({k: {"difference": v[0], "ci_low": v[1], "ci_high": v[2], "wilcoxon_p": p.get(k, np.nan),
                             "holm_p": h.get(k, np.nan)} for k, v in ci.items()}).T


def main():
    cfg = base_cfg()
    _, mhash = load_manifest(cfg)
    res = ROOT / cfg["paths"]["results"]
    splits = json.load(open(ROOT / cfg["paths"]["splits"] / "ltafdb_nested_cv.json"))
    out = res / "revision"
    out.mkdir(parents=True, exist_ok=True)
    nb, bs = cfg["evaluation"]["n_bootstrap"], cfg["evaluation"]["bootstrap_seed"]
    oracle = lambda th=0.5, md=30.0: {"kind": "oracle", "threshold": th, "D_min_s": md}
    with mp.Pool(WORKERS) as pool:
        # ---- internal out-of-fold
        jobs, tags, win = [], [], {}
        for sp in splits:
            for m in METHODS:
                net, _ = X.METHODS[m]
                d = res / "folds" / net / f"fold{sp['fold']}_seed0"
                done = json.load(open(d / "done.json"))
                L = done["cfg"]["windows"]["L_s"]
                path, T = str(d / "test_streams.pkl"), done["T_cal"]
                win.setdefault(m, []).append((path, T))
                for r in sp["test"]:
                    jobs.append(("ltafdb", r, path, T, done["decoder_specs"][m], TOLERANCES)); tags.append((m, sp["fold"], L))
            for r in sp["test"]:   # the reference occupancy r depends on the window length only
                jobs.append(("ltafdb", r, path, T, oracle(), TOLERANCES)); tags.append(("Oracle occupancy", sp["fold"], L))
                for th in (0.3, 0.7, 0.9):
                    jobs.append(("ltafdb", r, path, T, oracle(th), (0,))); tags.append((f"Oracle, threshold {th}", sp["fold"], L))
                jobs.append(("ltafdb", r, path, T, oracle(0.5, 0.0), (0,))); tags.append(("Oracle, no minimum duration", sp["fold"], L))
        parts = {}
        for (m, f, L), rr in zip(tags, pool.map(score, jobs, chunksize=17)):
            for t, row in rr:
                parts.setdefault((m, t), []).append(row | {"fold": f, "L_s": L})
        per_int = {k: pd.DataFrame(v) for k, v in parts.items()}
        rows = []
        wm = {m: E.window_metrics(pd.concat([X.calibrate(pd.read_pickle(p)[COLS], T) for p, T in v], ignore_index=True), cfg)
              for m, v in win.items() if m in ("CNN-GRU state", "BEAT-AF")}
        for (m, t), p in per_int.items():
            w = wm.get("BEAT-AF" if m == "BEAT-AF" else "CNN-GRU state") if m in METHODS else {}
            rows.append({"set": "LTAFDB", "method": m, "tolerance_s": t, "L_s": "selected"} | w | E.pooled_metrics(p))
            rows += [{"set": "LTAFDB", "method": m, "tolerance_s": t, "L_s": L} | E.pooled_metrics(g) for L, g in p.groupby("L_s")]
        # ---- Fig. 3 (decoder-threshold sweep, agreement, fragmentation) and duration strata
        shown = ["CNN-GRU state", MATCHED, "BEAT-AF"]
        curves = {}
        for m in shown:
            net, kind = X.METHODS[m]
            key, grid = ("theta_on", cfg["search"]["decoder_grid"]["theta_on"]) if kind == "state" else ("threshold", cfg["search"]["threshold_grid"])
            sj = []
            for th in grid:
                for sp in splits:
                    d = res / "folds" / net / f"fold{sp['fold']}_seed0"
                    done = json.load(open(d / "done.json"))
                    sj += [("ltafdb", r, str(d / "test_streams.pkl"), done["T_cal"], done["decoder_specs"][m] | {key: th}, (0,)) for r in sp["test"]]
            got = pd.DataFrame([x[0][1] for x in pool.map(score, sj, chunksize=17)])
            n = len(got) // len(grid)
            curves[m] = pd.DataFrame([{"threshold": th} | E.pooled_metrics(got.iloc[k * n:(k + 1) * n]) for k, th in enumerate(grid)])
        pd.concat(curves, names=["method"]).to_csv(out / "fig3a_tradeoff.csv")
        from src.metrics import figures as FIG
        FIG.figure3(curves, {m: per_int[(m, 0)] for m in shown}, out=ROOT / "paper" / "figures" / "fig3_episode_evidence.pdf")
        print("internal done", flush=True)

        # ---- decoder for the matched baseline, tuned on pooled out-of-fold LTAFDB streams only
        locked = json.load(open(res / "locked_configuration.json"))
        info = locked["methods"]["CNN-GRU state"]
        raw = pd.concat([pd.read_pickle(p) for p, _ in win["CNN-GRU state"]], ignore_index=True)
        assert abs(X.fit_calibration(raw) - info["T_cal"]) < 1e-3
        where = [(r, str(res / "folds" / "cnn_gru" / f"fold{sp['fold']}_seed0" / "test_streams.pkl")) for sp in splits for r in sp["test"]]
        serial = X.evaluate_streams
        X.evaluate_streams = lambda _s, spec, _c: pd.DataFrame(
            [r[0][1] for r in pool.map(score, [("ltafdb", r, p, info["T_cal"], spec, (0,)) for r, p in where], chunksize=3)])
        best = X.tune_decoder(None, "state", None, X.network_cfg(locked["config"], "cnn_gru"))
        X.evaluate_streams = serial
        locked["methods"][MATCHED] = {**info, "decoder_spec": best["spec"]}
        save_json({"decoder_spec": best["spec"], "T_cal": info["T_cal"], "tuned_on": "pooled out-of-fold LTAFDB",
                   "status": "post hoc, added after review; external data not used for tuning"}, out / "matched_decoder_locked.json")
        print("matched decoder", best["spec"], flush=True)

        # ---- external
        per_ext, nsr = {}, {}
        for m in METHODS:
            i = locked["methods"][m]
            for db in ("afdb", "nsrdb"):
                path = str(res / "external" / f"{i['net']}_seed0_{db}_streams.pkl")
                s = X.calibrate(pd.read_pickle(path)[COLS], i["T_cal"])
                rr = pool.map(score, [(db, r, path, i["T_cal"], i["decoder_spec"], TOLERANCES) for r in s.record.unique()], chunksize=1)
                per = {t: pd.DataFrame([dict(x)[t] for x in rr]) for t in TOLERANCES}
                if db == "nsrdb":
                    med, up = E.median_upper_bound(per[0].fe24_record, nb, bs)
                    nsr[m] = {"median_fe24": med, "upper95_fe24": up, "pooled_fe24": E.pooled_metrics(per[0])["fe24"],
                              "max_fe24": per[0].fe24_record.max(), "records_with_false": int((per[0].N_unmatched_pred > 0).sum())}
                    continue
                w = E.window_metrics(s, cfg)
                for t, p in per.items():
                    per_ext[(m, t)] = p
                    rows.append({"set": "AFDB", "method": m, "tolerance_s": t, "L_s": locked["config"]["windows"]["L_s"]} | w
                                | E.pooled_metrics(p) | {"burden_bias_pp": 100 * (p.B_pred - p.B_true).mean()})
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(nsr).T.to_csv(out / "nsrdb.csv")
        print("external done", flush=True)

        # ---- uncertainty
        names, bj = [], []
        for n, p in (("LTAFDB", per_int), ("AFDB", per_ext)):
            for a, b in (("CNN-GRU state", "BEAT-AF"), (MATCHED, "BEAT-AF"), ("CNN-GRU state", MATCHED)):
                names.append(f"{n}: {b} minus {a}"); bj.append(("paired", (p[(a, 0)], p[(b, 0)], nb, bs)))
            for m in METHODS:
                names.append(f"{n}|{m}")
                bj.append(("ci", (p[(m, 0)], nb, bs, ["episode_sensitivity", "episode_precision", "fe24", "fragmentation", "merging", "burden_mae_pp"])))
        got = dict(zip(names, pool.map(boot, bj, chunksize=1)))
    def burden_quartiles(p):
        e = 100 * (p.B_pred - p.B_true).abs().dropna()
        has_af = e[p.B_true > 0]
        return dict(zip(("q25", "median", "q75"), np.percentile(e, [25, 50, 75]))) | {"n": len(e)} | \
            dict(zip(("af_q25", "af_median", "af_q75"), np.percentile(has_af, [25, 50, 75]))) | \
            {"n_af": len(has_af), "records_over_20pp": int((e > 20).sum())}

    pd.DataFrame({f"{n}|{m}": burden_quartiles(p[(m, 0)]) for n, p in (("LTAFDB", per_int), ("AFDB", per_ext))
                  for m in METHODS}).T.to_csv(out / "burden_quartiles.csv")
    pd.concat({k: v for k, v in got.items() if "|" not in k}).to_csv(out / "paired_tests.csv")
    save_json({k: {q: list(map(float, z)) for q, z in v.items()} for k, v in got.items() if "|" in k}, out / "bootstrap_ci.json")
    save_json(result_meta(cfg, None, 0, None, mhash), out / "meta.json")


if __name__ == "__main__":
    main()
