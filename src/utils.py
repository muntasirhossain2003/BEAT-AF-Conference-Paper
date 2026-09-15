"""Shared utilities: configuration, hashing, seeds, environment and result metadata (Sec. 5.1)."""
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "configs" / "beat_af.json"):
    with open(path) as f:
        return json.load(f)


def cfg_get(cfg, dotted):
    node = cfg
    for k in dotted.split("."):
        node = node[k]
    return node


def cfg_set(cfg, dotted, value):
    """Return a deep copy of cfg with the dotted key replaced."""
    out = copy.deepcopy(cfg)
    node = out
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = value
    return out


def config_hash(cfg):
    blob = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path(cfg, key):
    return ROOT / cfg["paths"][key]


def code_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "src", "configs"], cwd=ROOT).decode().strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def environment_record():
    import scipy
    import wfdb
    rec = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
           "wfdb": wfdb.__version__, "os": platform.platform()}
    try:
        import torch
        rec.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return rec


def result_meta(cfg, fold=None, seed=None, checkpoint=None, manifest_hash=None):
    """Metadata required in every result file (Sec. 5.1)."""
    return {"config_hash": config_hash(cfg), "code_commit": code_commit(), "fold": fold, "seed": seed,
            "checkpoint": None if checkpoint is None else str(checkpoint), "manifest_hash": manifest_hash}


def _atomic(file, write):
    """Write to a temporary file and rename: a power cut never leaves a half-written result."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(file.name + ".tmp")
    write(tmp)
    os.replace(tmp, file)


def save_json(obj, file):
    def write(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2, default=_json_default)
    _atomic(file, write)


def save_pickle(obj, file):
    import pandas as pd
    _atomic(file, lambda tmp: pd.to_pickle(obj, tmp))


def save_torch(obj, file):
    import torch
    _atomic(file, lambda tmp: torch.save(obj, tmp))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
