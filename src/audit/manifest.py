"""Stage A + mandatory dataset audit (Sec. 4.3, 5.1): immutable per-recording manifest built from headers."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.audit import annotations as ann
from src.preprocess.signals import cache_record
from src.utils import ROOT, save_json, environment_record, sha256_file


def record_list(raw_dir, db):
    return [l.strip() for l in open(Path(raw_dir) / db / "RECORDS") if l.strip()]


def record_checksum(raw_dir, db, record):
    files = sorted(Path(raw_dir, db).glob(f"{record}.*"))
    files = [f for f in files if not f.name.endswith("-")]
    per = {f.name: sha256_file(f) for f in files}
    combined = hashlib.sha256("".join(f"{k}:{v}" for k, v in per.items()).encode()).hexdigest()
    return combined, per


def verify_physionet_sums(raw_dir, db, per_file):
    sums = {}
    for line in open(Path(raw_dir) / db / "SHA256SUMS.txt"):
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            sums[parts[1].strip()] = parts[0]
    return all(sums.get(k) == v for k, v in per_file.items())


def audit_row(cfg, db, record, stats, tab):
    ep_cfg = cfg["episodes"]
    dur = stats["duration_s"]
    lens = tab.end_s - tab.start_s
    ignored = float(lens[tab.label == -1].sum())
    af_iv = ann.af_intervals(tab)
    eps = ann.reference_episodes(tab, ep_cfg["min_duration_s"])
    ons, offs = ann.boundary_times(tab, dur)
    invalid_sig = stats.get("missing_s", 0.0) + stats.get("flatline_s", 0.0) + stats.get("noisy_s", 0.0)
    valid = max(dur - ignored - invalid_sig, 0.0) if stats["has_waveform"] else 0.0
    af_dur = float(sum(b - a for a, b in af_iv))
    row = dict(stats)
    row.update(valid_duration_s=valid, af_duration_s=af_dur, af_burden=af_dur / valid if valid > 0 else np.nan,
               episode_count=len(eps), onset_count=len(ons), offset_count=len(offs),
               afl_duration_s=float(lens[tab.rhythm == "afl"].sum()),
               junctional_duration_s=float(lens[tab.rhythm == "junctional"].sum()),
               unknown_duration_s=float(lens[tab.rhythm == "unknown"].sum()),
               ignored_duration_s=ignored)
    for lo, hi in ep_cfg["duration_groups_s"]:
        key = f"episodes_{lo}_{hi if hi else 'inf'}s"
        row[key] = sum(1 for a, b in af_iv if (b - a) >= lo and (hi is None or (b - a) < hi))
    if not stats["has_waveform"]:   # annotation-only record: listed, but no analysable time
        for k in list(row):
            if k.startswith(("af_", "episode", "onset_", "offset_", "afl_", "junctional_", "unknown_", "ignored_")):
                row[k] = np.nan
    row["preprocessing_version"] = cfg["preprocessing_version"]
    return row


def _one(cfg, raw_dir, cache_dir, db, record):
    stats, tab = cache_record(cfg, db, record, raw_dir, cache_dir)
    combined, per = record_checksum(raw_dir, db, record)
    stats["file_sha256"] = combined
    stats["physionet_checksum_ok"] = verify_physionet_sums(raw_dir, db, per)
    return audit_row(cfg, db, record, stats, tab)


def build_manifest(cfg, dbs=("ltafdb", "afdb", "nsrdb"), n_jobs=6, records=None):
    raw_dir, cache_dir, man_dir = (ROOT / cfg["paths"][k] for k in ("data_raw", "data_cache", "manifests"))
    man_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(db, r) for db in dbs for r in (records or {}).get(db, record_list(raw_dir, db))]
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(cfg, raw_dir, cache_dir, db, r) for db, r in jobs)
    man = pd.DataFrame(rows)
    man.to_csv(man_dir / "manifest.csv", index=False)
    mhash = sha256_file(man_dir / "manifest.csv")
    save_json({"manifest_sha256": mhash, "environment": environment_record()}, man_dir / "manifest_info.json")
    return man, mhash


def load_manifest(cfg):
    man_dir = ROOT / cfg["paths"]["manifests"]
    man = pd.read_csv(man_dir / "manifest.csv", dtype={"record": str})
    return man, sha256_file(man_dir / "manifest.csv")


def audit_table(man):
    """Table I: dataset audit summarised from the exact analysis manifest."""
    g = man[man.has_waveform].groupby("dataset")
    t = pd.DataFrame({
        "records_listed": man.groupby("dataset").size(),
        "usable_records": g.size(),
        "valid_hours": g.valid_duration_s.sum() / 3600,
        "af_hours": g.af_duration_s.sum() / 3600,
        "reference_episodes": g.episode_count.sum(),
        **{c: g[c].sum() for c in man.columns if c.startswith("episodes_")},
        "ignored_rhythm_hours": g.ignored_duration_s.sum() / 3600,
        "afl_hours": g.afl_duration_s.sum() / 3600,
        "junctional_hours": g.junctional_duration_s.sum() / 3600,
        "missing_or_flat_hours": (g.missing_s.sum() + g.flatline_s.sum()) / 3600,
        "noise_annotated_hours": g.noisy_s.sum() / 3600,
        "clipping_hours": g.clipping_s.sum() / 3600,
    })
    return t.reindex(["ltafdb", "afdb", "nsrdb"])
