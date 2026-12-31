# BEAT-AF

**BEAT-AF: Boundary- and Episode-Aware Tracking for Atrial Fibrillation Monitoring from Long-Term ECG**

Rafsan Jany, Muntasir Hossain, Maisha Rahman

Code for the paper submitted to the 2027 7th International Conference on Electrical Engineering and Information & Communication Technology (ICEEICT). The project scores atrial fibrillation (AF) monitoring by **episodes and whole records** (false episodes per 24 h, fragmentation, merging, onset and offset error, AF burden) and not only by independent windows.

## Main results

Internal: out-of-fold LTAFDB, 84 records. External: AFDB, 23 records. The external results of CNN-GRU + decoder are post hoc.

| Metric | CNN-GRU (int.) | CNN-GRU + decoder (int.) | BEAT-AF (int.) | CNN-GRU (ext.) | CNN-GRU + decoder (ext.) | BEAT-AF (ext.) |
|---|---|---|---|---|---|---|
| Window AUROC | 0.967 | 0.967 | 0.973 | 0.965 | 0.965 | 0.962 |
| Window F1 | 0.934 | 0.934 | 0.939 | 0.827 | 0.827 | 0.590 |
| Episode sensitivity | 0.340 | 0.151 | 0.142 | 0.668 | 0.460 | 0.296 |
| Episode precision | 0.111 | 0.473 | 0.417 | 0.071 | 0.539 | 0.788 |
| False episodes / 24 h | 90.0 | 5.5 | 6.5 | 205.3 | 9.2 | 1.9 |
| Fragmentation | 1.694 | 0.072 | 0.108 | 7.509 | 0.150 | 0.035 |
| Burden MAE (pp) | 8.15 | 7.85 | 7.77 | 15.69 | 11.05 | 28.58 |

What the results support:

- The causal episode decoder greatly reduces false episodes and fragmentation, for a plain CNN-GRU as well as for BEAT-AF.
- The transition, burden and topology losses are not supported as sources of improvement.
- Episode sensitivity falls, and burden estimation is not improved. On AFDB the burden error is clearly higher.

## Method

- **Encoder:** residual 1-D CNN on two-lead windows (10 s in the locked model).
- **Temporal model:** unidirectional GRU with AF state, onset and offset heads.
- **Training loss:** state, transition, burden, topology and smoothness terms.
- **Calibration:** temperature scaling.
- **Decoder:** causal three-state machine (non-AF, uncertain, AF) that outputs episodes and burden.

No step uses future samples.

## Data

| Dataset | Role | Records |
|---|---|---|
| [LTAFDB](https://physionet.org/content/ltafdb/1.0.0/) | development, nested subject-disjoint cross-validation | 84 |
| [AFDB](https://physionet.org/content/afdb/1.0.0/) | locked external test | 25 (23 with signals) |
| [NSRDB](https://physionet.org/content/nsrdb/1.0.0/) | locked false-episode stress test | 18 |

The recordings are not included. This command downloads them from PhysioNet (about 4.7 GB) and checks their SHA-256 sums:

```bash
python src/audit/download_datasets.py
```

## Repository structure

```
BEAT_AF.ipynb         full pipeline, from data audit to figures
run_full.py           runs the notebook with the full protocol and resumes after interruption
run_parallel.py       runs selected outer folds in separate processes
configs/beat_af.json  parameters, thresholds and search spaces
manifests/            per-record audit of the three datasets, with checksums
splits/               nested cross-validation splits
docs/                 study plan and record of the protocol revision
src/
  audit/              download, annotation mapping, manifest
  preprocess/         filtering, validity masks, windows, targets
  models/             network, training, nested CV, ablations, locking
  losses/             joint loss
  decode/             temperature scaling and causal episode decoder
  metrics/            metrics, statistics, figures, post-review analyses
tests/                unit and consistency tests
paper/                LaTeX source and figures
```

## Installation

Python 3.12. A CUDA GPU is recommended for training.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Reproducing the results

1. Download the data (see above).
2. For a quick check, open `BEAT_AF.ipynb`, set `SMOKE = True` and run all cells. This uses a few records and takes about 30 minutes.
3. For the full protocol, run `python run_full.py`. It takes about 3 days on an RTX 3060 Ti. After an interruption, run it again and it continues from the last saved state.
4. For the post-review analyses, run `python -m src.metrics.revision`. It uses the saved predictions and trains nothing.

Outputs are written to `results/`.

| Paper | Code |
|---|---|
| Table I | `src/audit/manifest.py` |
| Table II, internal and external | `src/metrics/evaluation.py`, `src/models/experiment.py` |
| Table II "+Dec.", Table IV, Fig. 3 | `src/metrics/revision.py` |
| Table III | `src/models/experiment.py` |
| Section IV-E, reference values | `src/metrics/ceiling.py`, `src/metrics/revision.py` |
| Figs. 2 and 4 | `src/metrics/figures.py` |

## Protocol notes

- The study plan is in [`docs/study_plan.pdf`](docs/study_plan.pdf). It is the original plan, so its title and expectations differ from the final paper.
- A first run had a defect in the model selection rule. It had already evaluated AFDB and NSRDB once. The defect and the correction are recorded in [`docs/PROTOCOL_REVISION.md`](docs/PROTOCOL_REVISION.md). For this reason the paper does not claim a zero-shot result.
- AFIB is labelled 1 and the other named non-AF rhythms 0. Atrial flutter, junctional rhythm and unknown intervals are ignored.
- The final calibration and decoder settings come from out-of-fold LTAFDB predictions and never from external data.

## Limitations

The datasets are retrospective and small in number of subjects, and the external databases are not strictly untouched. This is research code. It is not a medical device and must not be used for clinical decisions.

## Citation

```bibtex
@unpublished{jany2027beataf,
  author = {Jany, Rafsan and Hossain, Muntasir and Rahman, Maisha},
  title  = {{BEAT-AF}: Boundary- and Episode-Aware Tracking for Atrial Fibrillation Monitoring from Long-Term {ECG}},
  note   = {Submitted to the 2027 7th International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  year   = {2027}
}
```
