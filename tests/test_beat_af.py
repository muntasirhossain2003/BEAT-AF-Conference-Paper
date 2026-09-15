"""Unit and integration tests required by Sec. 10.3.  Run: python -m unittest discover -s tests -v"""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import annotations as ann
from src.decode.decoder import causal_state_decoder
from src.losses.joint import topology_loss, total_variation
from src.metrics import evaluation as E
from src.models.experiment import check_disjoint, make_splits
from src.models.network import BeatAF
from src.preprocess import windows as W
from src.utils import load_config, set_seed

CFG = load_config()
LAB = CFG["labels"]


class TestAnnotations(unittest.TestCase):
    def test_rhythm_changes_to_intervals(self):
        fs, n = 100, 10_000                                     # 100 s
        tab = ann.interval_table([1000, 3000, 3500, 6000, 8000], ["(N", "(AFIB", "(AFIB", "(AFL", "(N"], fs, n, LAB)
        expected = [(0, 10, "unknown", -1), (10, 30, "non_af", 0), (30, 60, "afib", 1), (60, 80, "afl", -1), (80, 100, "non_af", 0)]
        got = [(r.start_s, r.end_s, r.rhythm, r.label) for r in tab.itertuples()]
        self.assertEqual(got, expected)
        y, _ = ann.sample_labels(tab, fs, n)
        self.assertTrue((y[3000:6000] == 1).all() and (y[:1000] == -1).all() and (y[6000:8000] == -1).all())
        self.assertEqual(ann.reference_episodes(tab, 30), [(30.0, 60.0)])
        ons, offs = ann.boundary_times(tab, 100)
        self.assertEqual(list(ons), [30.0])
        self.assertEqual(list(offs), [60.0])


def synthetic_meta(fs=128, dur=600, af=(200, 400), invalid=None):
    n = fs * dur
    tab = ann.interval_table([0, af[0] * fs, af[1] * fs], ["(N", "(AFIB", "(N"], fs, n, LAB)
    y, cat = ann.sample_labels(tab, fs, n)
    valid = np.ones((2, n), np.uint8)
    if invalid:
        valid[:, invalid[0] * fs:invalid[1] * fs] = 0
    return n, {"y": y, "cat": cat, "valid": valid, "intervals": tab, "rpeaks": np.arange(0, n, fs)}


class TestWindows(unittest.TestCase):
    def test_synthetic_onset_offset_windows(self):
        n, meta = synthetic_meta()
        idx = W.build_window_index(CFG, "syn", n, meta)
        L = CFG["windows"]["L_s"]
        at = lambda t: idx[np.isclose(idx.t_s, t)].iloc[0]
        self.assertAlmostEqual(at(200).r, 0.0)
        self.assertAlmostEqual(at(215).r, 15 / L)
        self.assertAlmostEqual(at(230).r, 1.0)
        self.assertAlmostEqual(at(415).r, 15 / L)
        self.assertEqual(at(215).cls, 1)
        self.assertAlmostEqual(at(200).q_on, 1.0)
        self.assertAlmostEqual(at(400).q_off, 1.0)

    def test_no_positive_transition_before_onset(self):
        n, meta = synthetic_meta()
        idx = W.build_window_index(CFG, "syn", n, meta)
        self.assertTrue((idx.q_on[idx.t_s < 200] == 0).all())
        self.assertTrue((idx.q_off[idx.t_s < 400] == 0).all())
        self.assertTrue((idx.q_on[idx.t_s > 200 + CFG["targets"]["delta_b_s"]] == 0).all())

    def test_sequences_do_not_cross_invalid_gaps_or_records(self):
        n, meta = synthetic_meta(invalid=(300, 320))
        idx = W.build_window_index(CFG, "syn", n, meta)
        K = CFG["windows"]["K"]
        ends = W.chunk_ends(idx, K)
        seg = idx.segment.to_numpy()
        for e in ends:
            self.assertTrue((seg[e - K + 1:e + 1] == seg[e]).all() and seg[e] >= 0)
            rows = idx.iloc[e - K + 1:e + 1]
            self.assertTrue(rows.valid.all())
        # an invalid gap produces at least two segments
        self.assertGreaterEqual(len(np.unique(seg[seg >= 0])), 2)
        # windows overlapping the gap by more than 20% are invalid
        self.assertFalse(idx[np.isclose(idx.t_s, 320)].valid.iloc[0])


class TestLosses(unittest.TestCase):
    def test_topology_zero_one_two_episodes(self):
        for n_ep, seq in ((0, [0] * 10), (1, [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]), (2, [0, 1, 1, 0, 0, 0, 1, 1, 0, 0])):
            r = torch.tensor([seq], dtype=torch.float32)
            self.assertEqual(float(total_variation(r)) / 2, n_ep)
            self.assertAlmostEqual(float(topology_loss(r.clone(), r, 1.0)), 0.0)
        r = torch.tensor([[0, 0, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)
        frag = torch.tensor([[0, 0, 1, 0, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)
        self.assertGreater(float(topology_loss(frag, r, 1.0)), 0.0)


class TestMetrics(unittest.TestCase):
    def test_matching_and_iou_threshold(self):
        true = [(0, 100), (200, 300)]
        pred = [(10, 100), (250, 400)]
        self.assertAlmostEqual(E.iou(true[0], pred[0]), 0.9)
        self.assertAlmostEqual(E.iou(true[1], pred[1]), 0.25)
        m = E.match_episodes(true, pred, 0.30)
        self.assertEqual([(i, j) for i, j, _ in m], [(0, 0)])
        m = E.match_episodes(true, pred, 0.10)
        self.assertEqual(sorted((i, j) for i, j, _ in m), [(0, 0), (1, 1)])
        # one predicted episode cannot match two references
        m = E.match_episodes([(0, 100), (110, 200)], [(0, 200)], 0.1)
        self.assertEqual(len(m), 1)

    def _row(self, true_eps, pred_eps, dur=1000):
        fs = 128
        n = dur * fs
        changes, aux = [0], ["(N"]
        for a, b in true_eps:
            changes += [a * fs, b * fs]
            aux += ["(AFIB", "(N"]
        tab = ann.interval_table(changes, aux, fs, n, LAB)
        y, cat = ann.sample_labels(tab, fs, n)
        grid = E.record_grid({"y": y, "cat": cat, "valid": np.ones((2, n), np.uint8)}, fs, 1.0, 0.2)
        stream = pd.DataFrame({"r": np.zeros(5)})
        return E.evaluate_record("x", pred_eps, np.zeros(5, np.int8), stream, tab, grid, CFG, 0.3, 30)

    def test_fragmentation_and_merging(self):
        row = self._row([(100, 400)], [(100, 200), (220, 300), (320, 400)])
        self.assertEqual(row["frag_sum"], 2)
        self.assertEqual(row["merge_sum"], 0)
        row = self._row([(100, 200), (300, 400)], [(100, 400)])
        self.assertEqual(row["merge_sum"], 1)
        self.assertEqual(row["frag_sum"], 0)
        pooled = E.pooled_metrics(pd.DataFrame([row]))
        self.assertAlmostEqual(pooled["merging"], 1.0)

    def test_burden_with_ignored_intervals(self):
        fs, dur = 128, 100
        n = fs * dur
        tab = ann.interval_table([0, 20 * fs, 40 * fs, 60 * fs], ["(N", "(AFIB", "(AFL", "(N"], fs, n, LAB)
        y, cat = ann.sample_labels(tab, fs, n)
        grid = E.record_grid({"y": y, "cat": cat, "valid": np.ones((2, n), np.uint8)}, fs, 1.0, 0.2)
        # valid time = 100 - 20 s AFL = 80 s; AF = 20 s -> burden 0.25
        self.assertEqual(grid["v"].sum(), 80)
        row = E.evaluate_record("x", [(20, 60)], np.zeros(3, np.int8), pd.DataFrame({"r": np.zeros(3)}), tab, grid, CFG, 0.3, 10)
        self.assertAlmostEqual(row["B_true"], 0.25)
        self.assertAlmostEqual(row["B_pred"], 0.25)   # predicted AF over the ignored AFL block is not counted
        self.assertAlmostEqual(row["H_valid"], 80 / 3600)


class TestDecoder(unittest.TestCase):
    def test_causality_past_outputs_unchanged(self):
        rng = np.random.default_rng(0)
        n = 400
        t = np.arange(n) * 5.0 + 30
        p = np.clip(rng.random(n) * 0.3 + (np.arange(n) > 150) * 0.6, 0, 1)
        pon, poff = rng.random(n), rng.random(n)
        v = np.ones(n, bool)
        kw = dict(alpha=0.85, beta=0.7, theta_on=0.7, theta_off=0.7, K_on=2, K_off=2)
        eps1, z1 = causal_state_decoder(t, p, pon, poff, v, **kw)
        cut = 250
        p2, pon2, poff2 = p.copy(), pon.copy(), poff.copy()
        p2[cut:], pon2[cut:], poff2[cut:] = rng.random(n - cut), rng.random(n - cut), rng.random(n - cut)
        eps2, z2 = causal_state_decoder(t, p2, pon2, poff2, v, **kw)
        np.testing.assert_array_equal(z1[:cut], z2[:cut])
        closed1 = [e for e in eps1 if e[1] < t[cut - 1] - 5 * 10]
        closed2 = [e for e in eps2 if e[1] < t[cut - 1] - 5 * 10]
        self.assertEqual(closed1, closed2)

    def test_backdating_never_precedes_first_above_threshold(self):
        t = np.arange(10) * 5.0
        p = np.array([0.1, 0.1, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
        eps, _ = causal_state_decoder(t, p, None, None, np.ones(10, bool), 0.0, 1.0, 0.7, 0.7, 3, 3)
        self.assertEqual(eps[0][0], 10.0)


class TestSplits(unittest.TestCase):
    def test_group_split_disjointness(self):
        rng = np.random.default_rng(1)
        man = pd.DataFrame({"dataset": "ltafdb", "record": [f"{i:02d}" for i in range(84)], "has_waveform": True,
                            "af_burden": rng.random(84), "episode_count": rng.integers(0, 50, 84)})
        splits = make_splits(man, CFG)
        self.assertTrue(check_disjoint(splits))
        self.assertEqual(sorted(r for s in splits for r in s["test"]), sorted(man.record))


class TestReproducibility(unittest.TestCase):
    def test_cpu_smoke_exact(self):
        cfg = copy.deepcopy(CFG)
        cfg["model"].update(encoder_widths=[8, 8, 8, 8], gru_hidden=8)

        def run():
            set_seed(0)
            m = BeatAF(cfg, 17)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            g = torch.Generator().manual_seed(0)
            x = torch.randn(2, 3, 2, 256, generator=g)
            mask = torch.ones_like(x)
            rr = torch.zeros(2, 3, 17)
            losses = []
            for _ in range(3):
                z, zon, zoff = m(x, mask, rr)
                loss = z.pow(2).mean() + zon.abs().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
            return losses

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
