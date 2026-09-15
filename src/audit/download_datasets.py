"""Download the BEAT-AF public datasets from PhysioNet, unmodified, with SHA-256 verification.

Datasets (blueprint Table 1):
  ltafdb - Long-Term AF Database            (development)
  afdb   - MIT-BIH Atrial Fibrillation DB   (locked external evaluation)
  nsrdb  - MIT-BIH Normal Sinus Rhythm DB   (locked false-episode stress test)

Usage:  python download_datasets.py [ltafdb afdb nsrdb]
Re-running skips files whose checksum already matches.
"""
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/{db}/1.0.0/"
# PhysioNet's official AWS open-data mirror: identical files, much faster; physionet.org is the fallback
MIRROR = "https://physionet-open.s3.amazonaws.com/{db}/1.0.0/"
DATASETS = ["ltafdb", "afdb", "nsrdb"]
ROOT = Path(__file__).resolve().parents[2] / "data_raw"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, expected, retries=3):
    if dest.exists() and sha256(dest) == expected:
        return "skip"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            if sha256(tmp) == expected:
                tmp.replace(dest)
                return "ok"
        except Exception as e:  # network hiccup: retry
            err = e
        else:
            err = "checksum mismatch"
    return f"FAILED ({err})"


def download(db):
    out = ROOT / db
    out.mkdir(parents=True, exist_ok=True)
    sums_text = urllib.request.urlopen(BASE.format(db=db) + "SHA256SUMS.txt").read().decode()
    (out / "SHA256SUMS.txt").write_text(sums_text)
    entries = [line.split(maxsplit=1) for line in sums_text.splitlines() if line.strip()]
    # names ending in "-" are stale backup files listed in SHA256SUMS but not served (404)
    entries = [(h, name.strip()) for h, name in entries
               if name.strip() != "SHA256SUMS.txt" and not name.strip().endswith("-")]

    def job(entry):
        h, name = entry
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        status = fetch(MIRROR.format(db=db) + name, dest, h)
        if status.startswith("FAILED"):
            status = fetch(BASE.format(db=db) + name, dest, h)
        return name, status

    failures = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, (name, status) in enumerate(pool.map(job, entries), 1):
            if status.startswith("FAILED"):
                failures.append(name)
                print(f"[{db}] {name}: {status}", flush=True)
            if i % 25 == 0 or i == len(entries):
                print(f"[{db}] {i}/{len(entries)} files", flush=True)
    print(f"[{db}] done, {len(entries) - len(failures)} verified, {len(failures)} failed", flush=True)
    return failures


if __name__ == "__main__":
    dbs = sys.argv[1:] or DATASETS
    failed = {db: download(db) for db in dbs}
    sys.exit(1 if any(failed.values()) else 0)
