"""Run the nested cross-validation stages for a subset of outer folds.

Outer folds are independent (Sec. 5.10), so several folds can run in separate processes:

    python run_parallel.py --folds 0 1 2
    python run_parallel.py --folds 3 4

Each fold performs its inner search (Sec. 8.2) and then every network variant and seed
(Sec. 5.11-5.12). Finished candidates, epochs and fold units are skipped on re-run.
Afterwards run `python run_full.py`, which finds this work done and performs the evaluation,
locked external test and figures.
"""
import argparse
import json

import pandas as pd

from src.audit.manifest import load_manifest
from src.models import experiment as X
from src.utils import ROOT, load_config, save_json


def main(folds):
    cfg = load_config()
    man, manifest_hash = load_manifest(cfg)
    splits = json.load(open(ROOT / cfg["paths"]["splits"] / "ltafdb_nested_cv.json"))
    res = ROOT / cfg["paths"]["results"]
    (res / "folds").mkdir(parents=True, exist_ok=True)
    stores = X.Stores()
    nets = list(dict.fromkeys(net for net, _ in X.METHODS.values()))
    for sp in [s for s in splits if s["fold"] in folds]:
        f = res / "folds" / f"selected_config_fold{sp['fold']}.json"
        if f.exists():
            sel = json.load(open(f))
        else:
            sel, slog = X.inner_group_search(cfg, sp, stores, log=lambda m: print(m, flush=True))
            save_json(sel, f)
            pd.DataFrame(slog).to_csv(res / "folds" / f"search_log_fold{sp['fold']}.csv", index=False)
        sel["train"].update(cfg["train"])   # training budget is not part of the Table 2 search space
        for net in nets:
            for seed in (cfg["train"]["seeds"] if net == "beat_af" else [cfg["train"]["seed"]]):
                done = X.run_outer_fold(sel, sp, net, stores, seed, manifest_hash, log=lambda *_: None)
                print(f"fold {sp['fold']} {net:<22} seed {seed} best_epoch={done['best_epoch']} "
                      f"T_cal={done['T_cal']:.3f} {done['diagnostics']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    main(ap.parse_args().folds)
