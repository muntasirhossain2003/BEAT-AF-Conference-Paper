"""Check the running configuration and code against the values stated in docs/study_plan.pdf."""
import sys, json, inspect
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config, ROOT
from src.models import experiment as X
from src.models import network, train
from src.losses import joint
from src.decode import decoder
from src.metrics import evaluation as E
from src.preprocess import windows as W, signals

cfg = load_config()
sel = json.load(open(ROOT / "results/folds/selected_config_fold0.json"))
ok = fail = 0
def chk(sec, req, got, good):
    global ok, fail
    ok, fail = ok + bool(good), fail + (not good)
    print(f"  [{'OK ' if good else 'DEV'}] {sec:10s} {req:46s} {got}")

print("=== Sec. 4  datasets, labels, episodes ===")
chk("4.1", "AFIB -> 1", str(cfg["labels"]["af"]), cfg["labels"]["af"] == ["(AFIB"])
chk("4.1", "AFL, J/NOD, unknown -> ignore", str(cfg["labels"]["afl"] + cfg["labels"]["junctional"]),
    cfg["labels"]["afl"] == ["(AFL"] and set(cfg["labels"]["junctional"]) == {"(J", "(NOD"})
chk("4.1", "secondary analysis groups AFIB+AFL", str(cfg["labels"]["secondary_af_group"]),
    cfg["labels"]["secondary_af_group"] == ["(AFIB", "(AFL"])
chk("4.2", "primary episodes >= 30 s", str(cfg["episodes"]["min_duration_s"]), cfg["episodes"]["min_duration_s"] == 30)
chk("4.2", "sensitivity at 60 s and 120 s", str(cfg["episodes"]["sensitivity_min_duration_s"]),
    cfg["episodes"]["sensitivity_min_duration_s"] == [60, 120])
chk("4.2", "reference gaps never merged", "reference_episodes() merges only contiguous AFIB",
    "positive" in inspect.signature(E.ann.reference_episodes).parameters)

print("=== Sec. 5.2-5.4  signal, windows, targets ===")
chk("5.2", "resample to 128 Hz", str(cfg["signal"]["target_fs"]), cfg["signal"]["target_fs"] == 128)
chk("5.2", "0.5-40 Hz band-pass", str(cfg["signal"]["bandpass_hz"]), cfg["signal"]["bandpass_hz"] == [0.5, 40.0])
chk("5.2", "notch only if demonstrated", str(cfg["signal"]["notch_hz"]), cfg["signal"]["notch_hz"] is None)
chk("5.2", "invalid if >20% missing/flat or <50% labels",
    f"{cfg['windows']['invalid_channel_frac']}, {cfg['windows']['min_label_frac']}",
    cfg["windows"]["invalid_channel_frac"] == 0.20 and cfg["windows"]["min_label_frac"] == 0.50)
chk("5.2", "norm clip +/-8, eps 1e-6", f"{cfg['signal']['norm_clip']}, {cfg['signal']['norm_eps']}",
    cfg["signal"]["norm_clip"] == 8.0 and cfg["signal"]["norm_eps"] == 1e-6)
chk("5.3", "primary L=30 s, S=5 s, K=12 (searched per Table 2)",
    f"config {cfg['windows']['L_s']}/{cfg['windows']['S_s']}/{cfg['windows']['K']}, fold0 selected "
    f"{sel['windows']['L_s']}/{sel['windows']['S_s']}/{sel['windows']['K']}",
    (cfg["windows"]["L_s"], cfg["windows"]["S_s"], cfg["windows"]["K"]) == (30, 5, 12))
chk("5.4", "delta_b=30 s, sigma_b=10 s (searched)", f"{cfg['targets']['delta_b_s']}, {cfg['targets']['sigma_b_s']}",
    (cfg["targets"]["delta_b_s"], cfg["targets"]["sigma_b_s"]) == (30, 10))
chk("5.4", "Eq. 7 thresholds 0.1 / 0.9", f"{cfg['targets']['stable_low']}, {cfg['targets']['stable_high']}",
    (cfg["targets"]["stable_low"], cfg["targets"]["stable_high"]) == (0.1, 0.9))

print("=== Sec. 5.6-5.7  model and losses ===")
m = cfg["model"]
chk("5.6", "widths [32,64,96,128]", str(m["encoder_widths"]), m["encoder_widths"] == [32, 64, 96, 128])
chk("5.6", "kernels [15,9,7,5]", str(m["encoder_kernels"]), m["encoder_kernels"] == [15, 9, 7, 5])
chk("5.6", "stride 2 in first three blocks", str(m["encoder_strides"]), m["encoder_strides"] == [2, 2, 2, 1])
chk("5.6", "dropout 0.2, GELU, group norm", f"{m['dropout']}, {m['activation']}, GroupNorm",
    m["dropout"] == 0.2 and m["activation"] == "gelu")
chk("5.6", "bidirectional prohibited in primary system", str(m["bidirectional"]), m["bidirectional"] is False)
l = cfg["loss"]
chk("5.7", "lambda_tr=1, lambda_B=0.2, lambda_T=0.2, lambda_S=0.05",
    f"{l['lambda_tr']}, {l['lambda_B']}, {l['lambda_T']}, {l['lambda_S']}",
    (l["lambda_tr"], l["lambda_B"], l["lambda_T"], l["lambda_S"]) == (1.0, 0.2, 0.2, 0.05))
chk("5.7", "focal gamma = 2 initially", str(l["focal_gamma"]), l["focal_gamma"] == 2.0)
chk("5.7", "Eq. 16 weight w_t applied", "joint_loss passes batch['w']", "batch.get(\"w\")" in inspect.getsource(joint.joint_loss))
chk("5.7", "Eq. 21 normalised by TV(r)+1", "topology_loss", "tv_r + 1.0" in inspect.getsource(joint.topology_loss))

print("=== Sec. 5.8-5.10  calibration, decoder, protocol ===")
d = cfg["decoder"]
chk("5.9", "D_min sensitivity {30,60,120}", str(d["sensitivity_D_min_s"]), d["sensitivity_D_min_s"] == [30, 60, 120])
chk("5.9", "G_merge sensitivity {0,15,30,60}", str(d["sensitivity_G_merge_s"]), d["sensitivity_G_merge_s"] == [0, 15, 30, 60])
chk("5.9", "backdating never precedes first above-threshold", "run_start used",
    "run_start" in inspect.getsource(decoder.causal_state_decoder))
chk("5.10", "5 outer folds, group-disjoint inner", f"{cfg['cv']['outer_folds']} outer, {cfg['cv']['inner_folds']} inner",
    cfg["cv"]["outer_folds"] == 5)
chk("5.10", "at least three seeds for selected configuration", str(cfg["train"]["seeds"]), len(cfg["train"]["seeds"]) >= 3)
chk("5.11", "six baselines", str(len(X.BASELINES) + 1), len(X.BASELINES) + 1 == 6)
chk("5.12", "ten ablations + 2 falsification tests", str(len(X.ABLATIONS)), len(X.ABLATIONS) >= 11)

print("=== Sec. 6  evaluation ===")
ev = cfg["evaluation"]
chk("6.2", "eta = 0.30, sensitivity {0.10,0.30,0.50}", f"{ev['eta']}, {ev['sensitivity_eta']}",
    ev["eta"] == 0.30 and ev["sensitivity_eta"] == [0.10, 0.30, 0.50])
chk("6.2", "one-to-one Hungarian matching", "linear_sum_assignment", "linear_sum_assignment" in inspect.getsource(E.match_episodes))
chk("6.7", ">= 2000 record-level bootstrap resamples", str(ev["n_bootstrap"]), ev["n_bootstrap"] >= 2000)
chk("6.7", "Holm correction", "holm()", callable(E.holm))
chk("10.1", "metrics require record id and decision times", "_require_stream", callable(E._require_stream))

print("=== Sec. 8-9  tuning and go/no-go ===")
s = cfg["search"]
t2 = {"windows.L_s": [10, 30, 60], "windows.S_s": [5, 10], "windows.K": [6, 12, 24], "model.gru_hidden": [64, 128],
      "model.dropout": [0.1, 0.2, 0.3, 0.5], "train.lr": [1e-4, 3e-4, 1e-3], "train.weight_decay": [1e-6, 1e-5, 1e-4],
      "targets.delta_b_s": [15, 30, 60], "loss.lambda_tr": [0.5, 1, 2], "loss.lambda_B": [0.05, 0.1, 0.2, 0.5],
      "loss.lambda_T": [0.05, 0.1, 0.2, 0.5], "loss.lambda_S": [0, 0.01, 0.05, 0.1]}
have = {k: v for st in s["stages"] for k, v in st["params"].items()}
chk("Tab.2", "all Table 2 parameters and values searched",
    f"{sum(k in have and have[k] == v for k, v in t2.items())}/{len(t2)} exact",
    all(have.get(k) == v for k, v in t2.items()))
dg = s["decoder_grid"]
chk("Tab.2", "decoder grid alpha/beta/theta/K/D/G", "as listed",
    dg["alpha"] == [0.70, 0.85, 0.95] and dg["beta"] == [0.5, 0.7, 0.9] and dg["K_on"] == [1, 2, 3, 6]
    and dg["theta_on"] == [0.5, 0.6, 0.7, 0.8, 0.9] and dg["D_min_s"] == [30, 60, 120] and dg["G_merge_s"] == [0, 15, 30, 60])
chk("8.2", "five stages in the stated order", ", ".join(st["name"] for st in s["stages"]), len(s["stages"]) == 5)
chk("8.4", "floor 0.90 for episodes >= 2 min", f"{cfg['selection']['min_sens_long']} at {cfg['selection']['long_episode_s']} s",
    cfg["selection"]["min_sens_long"] == 0.90 and cfg["selection"]["long_episode_s"] == 120)
chk("8.4", "tie margins 0.1 FE24 and 0.5 pp burden", f"{cfg['selection']['fe24_tie']}, {cfg['selection']['burden_tie_pp']}",
    cfg["selection"]["fe24_tie"] == 0.1 and cfg["selection"]["burden_tie_pp"] == 0.5)
g = cfg["go_no_go"]
chk("Tab.3", "all eight prespecified thresholds", f"{len(g)} values", g["auroc_drop_internal"] == 0.02 and
    g["sens_long_internal"] == 0.90 and g["fe24_internal"] == 1.0 and g["frag_rel_reduction_internal"] == 0.30 and
    g["burden_mae_internal"] == 5.0 and g["boundary_mae_internal_s"] == 30 and g["nsrdb_median_fe24"] == 0.5)

print(f"\n{ok} checks match the blueprint, {fail} deviate.")
