"""Rhythm annotation mapping to a common interval representation (Sec. 4.1, Eq. 1) and reference episodes (Sec. 4.2)."""
import numpy as np
import pandas as pd

# category codes
NONAF, AF, AFL, JUNC, UNKNOWN = 0, 1, 2, 3, 4
CATEGORY_NAMES = {NONAF: "non_af", AF: "afib", AFL: "afl", JUNC: "junctional", UNKNOWN: "unknown"}


def rhythm_category(aux, labels):
    if aux in labels["af"]:
        return AF
    if aux in labels["non_af"]:
        return NONAF
    if aux in labels["afl"]:
        return AFL
    if aux in labels["junctional"]:
        return JUNC
    return UNKNOWN


def primary_label(category):
    """Eq. (1): 1 for AFIB, 0 for non-AF, -1 (ignore) for AFL, J and unknown."""
    return {AF: 1, NONAF: 0}.get(category, -1)


def interval_table(change_samples, change_aux, fs, n_samples, labels, whole_record_rhythm=None):
    """IntervalTable (Sec. 10.1): start, end (s), harmonized rhythm, source annotation, label.

    Annotation j holds on [c_j, c_{j+1}); time before the first rhythm annotation is unknown.
    """
    rows = []
    duration = n_samples / fs
    if whole_record_rhythm is not None:
        cat = rhythm_category(whole_record_rhythm, labels)
        rows.append((0.0, duration, CATEGORY_NAMES[cat], whole_record_rhythm, primary_label(cat)))
    else:
        order = np.argsort(change_samples, kind="stable")
        cs = [change_samples[i] / fs for i in order]
        ca = [change_aux[i] for i in order]
        if not cs or cs[0] > 0:
            rows.append((0.0, cs[0] if cs else duration, "unknown", "", -1))
        for j, (c, a) in enumerate(zip(cs, ca)):
            end = cs[j + 1] if j + 1 < len(cs) else duration
            if end <= c:
                continue
            cat = rhythm_category(a, labels)
            rows.append((c, end, CATEGORY_NAMES[cat], a, primary_label(cat)))
    df = pd.DataFrame(rows, columns=["start_s", "end_s", "rhythm", "source", "label"])
    return merge_adjacent(df)


def merge_adjacent(df):
    """Merge consecutive intervals carrying the same harmonized rhythm (repeated annotations)."""
    if df.empty:
        return df
    out = [df.iloc[0].to_dict()]
    for r in df.iloc[1:].to_dict("records"):
        if r["rhythm"] == out[-1]["rhythm"] and abs(r["start_s"] - out[-1]["end_s"]) < 1e-9:
            out[-1]["end_s"] = r["end_s"]
        else:
            out.append(r)
    return pd.DataFrame(out)


def sample_labels(intervals, fs, n_samples):
    """Sample-level primary label y(s) in {1, 0, -1} and category code at rate fs."""
    y = np.full(n_samples, -1, dtype=np.int8)
    cat = np.full(n_samples, UNKNOWN, dtype=np.int8)
    code = {v: k for k, v in CATEGORY_NAMES.items()}
    for r in intervals.itertuples():
        a, b = int(round(r.start_s * fs)), int(round(r.end_s * fs))
        y[a:b] = r.label
        cat[a:b] = code[r.rhythm]
    return y, cat


def af_intervals(intervals, positive=("afib",)):
    """Contiguous AF intervals [a, b] in seconds (ignored intervals break contiguity)."""
    iv = intervals[intervals.rhythm.isin(positive)]
    eps = []
    for r in iv.itertuples():
        if eps and abs(r.start_s - eps[-1][1]) < 1e-9:
            eps[-1][1] = r.end_s
        else:
            eps.append([r.start_s, r.end_s])
    return [tuple(e) for e in eps]


def reference_episodes(intervals, min_duration_s, positive=("afib",)):
    """Reference episodes: contiguous AFIB intervals lasting at least min_duration_s (Sec. 4.2).
    Short non-AF gaps are NOT merged in the reference standard."""
    return [(a, b) for a, b in af_intervals(intervals, positive) if b - a >= min_duration_s]


def boundary_times(intervals, n_duration_s, positive=("afib",)):
    """Annotated AF onset times {a_j} and offset times {b_j}; record start/end are not boundaries."""
    ons, offs = [], []
    for a, b in af_intervals(intervals, positive):
        if a > 0:
            ons.append(a)
        if b < n_duration_s:
            offs.append(b)
    return np.array(ons), np.array(offs)
