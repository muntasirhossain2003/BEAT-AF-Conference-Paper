"""Stage B: signal harmonization and validity masks (Sec. 5.2), plus automatic R-peak detection (Sec. 5.5).

Raw WFDB files are read unmodified; every derived array is cached once in data_cache/<db>/<record>.npz.
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import wfdb
from scipy import signal as sps

from src.audit import annotations as ann


def _runs(mask):
    """Start/stop indices of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def quality_masks(d_signal, fmt, fs, flat_min_s):
    """Per-channel missing, flatline and clipping masks at the raw rate (step 1 of Sec. 5.2)."""
    bits = {"16": 16, "212": 12, "80": 8, "61": 16, "310": 10, "311": 10}.get(str(fmt), 16)
    dmin, dmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    missing = d_signal == dmin                      # WFDB invalid-sample value
    clipped = (d_signal == dmax) | (d_signal == dmin + 1)
    flat = np.zeros_like(missing)
    n_flat = int(round(flat_min_s * fs))
    for c in range(d_signal.shape[0]):
        same = np.concatenate([[False], np.diff(d_signal[c]) == 0])
        a, b = _runs(same)
        long = (b - (a - 1)) >= n_flat
        for s, e in zip(a[long], b[long]):
            flat[c, max(s - 1, 0):e] = True
    return missing, flat & ~missing, clipped & ~missing


def resample_poly(x, fs_in, fs_out):
    """Eq. (2): polyphase resampling with the implementation's antialiasing filter."""
    if fs_in == fs_out:
        return x
    fr = Fraction(int(fs_out), int(fs_in)).limit_denominator(1000)
    return sps.resample_poly(x, fr.numerator, fr.denominator, axis=-1)


def resample_mask(mask, fs_in, fs_out, n_out):
    idx = np.minimum((np.arange(n_out) * fs_in / fs_out).astype(np.int64), mask.shape[-1] - 1)
    return mask[..., idx]


def causal_bandpass(x, fs, band, order):
    """Step 3: 0.5-40 Hz band-pass. A causal (forward-only) Butterworth keeps the pipeline causal."""
    sos = sps.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sps.sosfilt(sos, x, axis=-1)


def causal_notch(x, fs, f0):
    b, a = sps.iirnotch(f0, 30.0, fs)
    return sps.lfilter(b, a, x, axis=-1)


def mains_ratio(x, fs, f0):
    """Relative power at f0 (+/-1 Hz) versus 5-40 Hz, used by the audit to decide whether a notch is needed."""
    f, p = sps.welch(x[: int(600 * fs)], fs=fs, nperseg=int(4 * fs))
    band = (f >= 5) & (f <= 40)
    mains = (f >= f0 - 1) & (f <= f0 + 1)
    return float(p[mains].sum() / (p[band].sum() + 1e-12)) if mains.any() else 0.0


def detect_rpeaks(x, fs):
    """Causal energy-based QRS detector on one lead (filtered, derivative, squared, 150-ms causal integration,
    threshold from the past 8 s only). Returns sample indices of detected beats."""
    sos = sps.butter(2, [5, 15], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfilt(sos, np.nan_to_num(x))
    e = np.diff(y, prepend=y[0]) ** 2
    w = max(1, int(0.15 * fs))
    env = sps.lfilter(np.ones(w) / w, [1.0], e)
    blk = int(2 * fs)
    nblk = len(env) // blk
    if nblk < 1:
        return np.array([], dtype=np.int64)
    p95 = np.percentile(env[: nblk * blk].reshape(nblk, blk), 95, axis=1)
    # threshold for block i uses blocks i-4..i-1 (strictly past); first blocks use their own level
    past = np.array([p95[max(0, i - 4):i].max() if i > 0 else p95[0] for i in range(nblk)])
    thr = 0.3 * np.repeat(past, blk)
    thr = np.concatenate([thr, np.full(len(env) - len(thr), thr[-1])])
    peaks, _ = sps.find_peaks(env, distance=int(0.25 * fs))
    return peaks[env[peaks] >= thr[peaks]]


def read_rhythm(db, rec_path, cfg_db, fs, n):
    labels_cfg = cfg_db["_labels"]
    if cfg_db["rhythm_ann"] is None:
        return ann.interval_table([], [], fs, n, labels_cfg, whole_record_rhythm="(N"), "none (database: normal sinus rhythm)"
    a = wfdb.rdann(str(rec_path), cfg_db["rhythm_ann"])
    idx = [i for i, s in enumerate(a.aux_note) if s and s.startswith("(")]
    tab = ann.interval_table([a.sample[i] for i in idx], [a.aux_note[i].strip("\x00") for i in idx], fs, n, labels_cfg)
    return tab, f"{cfg_db['rhythm_ann']} (reference)"


def quality_intervals(a, n_samples, n_sig):
    """Database signal-quality notes (Sec. 5.2 step 1): WFDB '~' annotations mark a change of signal
    quality that holds until the next '~'; the subtype is a per-channel noise bitmask (bit c = channel c)."""
    noisy = np.zeros((n_sig, n_samples), dtype=bool)
    marks = [(a.sample[i], a.subtype[i]) for i in range(len(a.symbol)) if a.symbol[i] == "~"]
    for k, (s, st) in enumerate(marks):
        e = marks[k + 1][0] if k + 1 < len(marks) else n_samples
        for c in range(n_sig):
            if int(st) >> c & 1:
                noisy[c, s:e] = True
    return noisy


def read_reference_beats(rec_path, beat_ann):
    beat_symbols = set("NLRBAaJSVrFejnE/fQ?")
    for ext in (beat_ann or "").split("|"):
        if ext and Path(f"{rec_path}.{ext}").exists():
            a = wfdb.rdann(str(rec_path), ext)
            keep = np.array([s in beat_symbols for s in a.symbol], dtype=bool)
            return a.sample[keep], ext
    return None, None


def cache_record(cfg, db, record, raw_dir, cache_dir):
    """Read one record, build masks/labels, resample to 128 Hz, band-pass, detect R peaks and cache.
    Returns the per-record audit statistics used by the manifest."""
    rec_path = Path(raw_dir) / db / record
    sc = cfg["signal"]
    cfg_db = dict(cfg["datasets"][db], _labels=cfg["labels"])
    hdr = wfdb.rdheader(str(rec_path))
    out = {"dataset": db, "record": record, "fs": hdr.fs, "channels": hdr.n_sig,
           "channel_names": "|".join(hdr.sig_name or []), "has_waveform": hdr.n_sig > 0 and Path(f"{rec_path}.dat").exists()}
    n_raw = hdr.sig_len
    tab, rhythm_prov = read_rhythm(db, rec_path, cfg_db, hdr.fs, n_raw)
    out.update(rhythm_annotation=rhythm_prov, duration_s=n_raw / hdr.fs)
    if not out["has_waveform"]:
        return out, tab
    r = wfdb.rdrecord(str(rec_path), physical=False)
    d = r.d_signal.T.astype(np.int32)
    missing, flat, clipped = quality_masks(d, hdr.fmt[0], hdr.fs, sc["flat_min_s"])
    noisy = np.zeros_like(missing)
    for ext in ("atr", "qrs"):
        if Path(f"{rec_path}.{ext}").exists():
            noisy |= quality_intervals(wfdb.rdann(str(rec_path), ext), n_raw, hdr.n_sig)
    out["noisy_s"] = float(noisy.any(0).sum() / hdr.fs)
    x = (d - np.array(r.baseline)[:, None]) / np.array(r.adc_gain)[:, None]
    x[missing] = 0.0
    fs = cfg["signal"]["target_fs"]
    x = resample_poly(x, hdr.fs, fs)
    n = x.shape[-1]
    invalid = resample_mask(missing | flat | noisy, hdr.fs, fs, n)
    out["mains_ratio_50"] = mains_ratio(x[0], fs, 50)
    out["mains_ratio_60"] = mains_ratio(x[0], fs, 60)
    x = causal_bandpass(x, fs, sc["bandpass_hz"], sc["bandpass_order"])
    if sc["notch_hz"]:
        x = causal_notch(x, fs, sc["notch_hz"])
    x[invalid] = 0.0
    y, cat = ann.sample_labels(tab, fs, n)
    lead = 0 if invalid[0].mean() <= invalid[1].mean() else 1
    peaks = detect_rpeaks(x[lead], fs)
    peaks = peaks[~invalid[lead, peaks]]
    ref, ref_src = read_reference_beats(rec_path, cfg_db["beat_ann"])
    ref = None if ref is None else np.unique(np.round(ref * fs / hdr.fs).astype(np.int64))
    Path(cache_dir, db).mkdir(parents=True, exist_ok=True)
    np.save(Path(cache_dir, db, f"{record}_sig.npy"), x.astype(np.float16))
    np.savez_compressed(Path(cache_dir, db, f"{record}_meta.npz"), valid=(~invalid).astype(np.uint8), y=y, cat=cat,
                        rpeaks=peaks, ref_beats=ref if ref is not None else np.array([], dtype=np.int64),
                        has_ref_beats=ref is not None)
    tab.to_csv(Path(cache_dir, db, f"{record}_intervals.csv"), index=False)
    out.update(missing_s=float(missing.any(0).sum() / hdr.fs), flatline_s=float(flat.any(0).sum() / hdr.fs),
               clipping_s=float(clipped.any(0).sum() / hdr.fs), beat_annotation=ref_src or "none",
               n_detected_beats=int(len(peaks)), n_reference_beats=int(0 if ref is None else len(ref)))
    return out, tab


def load_cached(cfg, db, record, mmap=True):
    cd = Path(__file__).resolve().parents[2] / cfg["paths"]["data_cache"] / db
    sig = np.load(cd / f"{record}_sig.npy", mmap_mode="r" if mmap else None)
    meta = dict(np.load(cd / f"{record}_meta.npz"))
    import pandas as pd
    meta["intervals"] = pd.read_csv(cd / f"{record}_intervals.csv", keep_default_na=False)
    return sig, meta
