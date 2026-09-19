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

from src.audit.manifest import build_manifest, load_manifest
from src.models import experiment as X
from src.utils import ROOT, load_config, save_json


def main(folds):
    cfg = load_config()
    if not (ROOT / cfg["paths"]["manifests"] / "manifest.csv").exists():
        build_manifest(cfg)                      # Stage A/B: audit and cache (Sec. 4.3, 5.1-5.2)
    man, manifest_hash = load_manifest(cfg)
    split_file = ROOT / cfg["paths"]["splits"] / "ltafdb_nested_cv.json"
    if not split_file.exists():
        splits = X.make_splits(man, cfg, seed=cfg["train"]["seed"])   # Sec. 5.10
        X.check_disjoint(splits)
        save_json(splits, split_file)
    splits = json.load(open(split_file))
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
                done = X.run_outer_fold(sel, sp, net, stores, seed, manifest_hash,
                                        log=X._epoch_log(f"fold {sp['fold']} {net} seed {seed}"))
                print(f"fold {sp['fold']} {net:<22} seed {seed} best_epoch={done['best_epoch']} "
                      f"T_cal={done['T_cal']:.3f} {done['diagnostics']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    main(ap.parse_args().folds)
