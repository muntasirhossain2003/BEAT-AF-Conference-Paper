# BEAT-AF

**Boundary- and Episode-Aware Tracking for Reliable Atrial Fibrillation Burden Estimation from Long-Term ECG**

Code for the six-page IEEE conference paper described in [`idea_main.pdf`](idea_main.pdf). The project scores AF monitoring by **episodes and record-level burden** (onset/offset delay, false episodes per 24 h, fragmentation, merging, burden error), not by independent window classification. The pipeline has these parts:

- **Encoder:** a causal 1-D CNN over 30-s two-lead windows.
- **Temporal model:** a unidirectional GRU with state, onset and offset heads.
- **Training loss:** state, transition, burden, topology and stable-region smoothness terms combined.
- **Calibration:** temperature scaling.
- **Decoding:** a causal finite-state episode decoder.

## Datasets

| Dataset | Role | Records |
|---|---|---|
| [LTAFDB](https://physionet.org/content/ltafdb/1.0.0/) | development, nested subject-disjoint CV | 84 |
| [AFDB](https://physionet.org/content/afdb/1.0.0/) | locked zero-shot external evaluation | 25 (23 with signals) |
| [NSRDB](https://physionet.org/content/nsrdb/1.0.0/) | locked false-episode stress test | 18 |

Download (about 4.7 GB, SHA-256 verified against PhysioNet, resumable):

```bash
python src/audit/download_datasets.py
```

## Project structure

```
BEAT_AF.ipynb            end-to-end notebook (runs the whole blueprint in order)
configs/beat_af.json     every parameter, threshold and search space from the blueprint
data_raw/{ltafdb,afdb,nsrdb}/   unmodified PhysioNet WFDB files
data_cache/              resampled/filtered signals, masks, labels, window indices
manifests/               immutable per-record audit manifest + environment record
splits/                  nested cross-validation splits
results/{folds,external,ablations,figures}/   all outputs (tables, streams, checkpoints, figures)
src/
  audit/       download, rhythm-annotation mapping, manifest (Sec. 4)
  preprocess/  resampling, band-pass, validity masks, R peaks, windows, targets, sampler (Sec. 5.2-5.5)
  models/      network, training, nested CV, baselines, ablations, locking (Sec. 5.6, 5.10-5.12)
  losses/      joint loss, Eqs. 16-23
  decode/      temperature scaling and causal episode decoder (Sec. 5.8-5.9)
  metrics/     episode/window/burden metrics, bootstrap statistics, figures (Sec. 6-7)
tests/                   unit and integration tests (Sec. 10.3)
```

## Setup

Python 3.12 with PyTorch (CUDA), NumPy, SciPy, pandas, scikit-learn, wfdb, joblib, matplotlib, nbformat/nbconvert. Training runs on the GPU automatically when one is available.

```bash
python -m unittest discover -s tests -v
```

## Running

Open `BEAT_AF.ipynb` and run all cells.

- `SMOKE = True` runs the complete pipeline on a few records with tiny training budgets. Outputs go to `*_smoke/` folders. It checks that everything executes and takes about 30 minutes.
- `SMOKE = False` runs the full blueprint protocol and takes about 3 days on an RTX 3060 Ti. Most of that time is the staged inner hyperparameter search.

The notebook goes through these steps in order:
1. audit and Table I
2. label-alignment check
3. splits
4. nested CV for all baselines and ablations
5. internal Table II and Table III
6. falsification tests
7. sensitivity analyses
8. paired statistics
9. locked configuration, then a single AFDB/NSRDB evaluation
10. go/no-go decision (Table 3)
11. Figures 1–3
12. training diagnostics

### Interruptions (power cuts)

Re-run the notebook from the top. It continues where it stopped:
- **Training:** a full training state (model, optimizer, random-number states, history, best weights) is saved after every epoch.
- **Hyperparameter search:** each candidate's score is cached, so finished candidates are skipped.
- **Outer folds:** each fold saves its inner phase and its refit phase separately.
- **Final models:** finished models and external prediction streams are reused.
- **File writes:** every result is written atomically, so a cut never leaves a corrupt file.

External AFDB/NSRDB predictions are produced **once** and never recomputed.

## Implementation decisions

These are choices the blueprint leaves open, all set in `configs/beat_af.json`:

- **Rhythm labels:** AFIB → 1. N and the other named non-AF rhythms (SBR, B, T, VT, SVTA, AB, IVR, …) → 0. AFL, J/NOD and unknown are ignored. NSRDB, which has no rhythm annotations, is labelled N.
- **Filtering:** the band-pass filter is a causal (forward-only) Butterworth, so no step uses future samples.
- **RR branch:** optional and off in the primary model. It is evaluated through the RR-only, fused and oracle-R-peak ablations.
- **Hyperparameter search:** Table 2 values are searched one parameter at a time, in the Sec. 8.2 stage order. The decoder is tuned by coordinate search. Both use the Sec. 8.4 lexicographic rule.
- **Refit length:** outer-fold refits use the best epoch found with inner-validation early stopping.
- **Final calibration and decoder:** the final model's calibration and decoder come from pooled out-of-fold LTAFDB streams, never from external data.
- **Huber deltas:** δ_B = 0.1 and δ_T = 1.0.

All thresholds in Table 3 are fixed before any external result is examined.
