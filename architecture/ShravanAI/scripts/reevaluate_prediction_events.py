"""Re-evaluate the saved ConvLSTM checkpoints at event level, without retraining.

Used for two things:
  1. Re-reporting the KFall numbers under the current alarm rule in
     `prediction.events` (alarm raised at the window's END; lead time measured
     from there). The production model's and every CV fold's threshold is
     re-selected on that model's own validation subjects with the
     pre-registered rule, then applied once to its test subjects.
  2. The causal-filter check: point --manifest/--cache-dir at KFall harmonized
     with a forward-only filter (see harmonize_dataset.py --causal-filter).
     The models were trained on zero-phase data and are NOT retrained.

Run from architecture/ShravanAI:
    python scripts/reevaluate_prediction_events.py
    python scripts/harmonize_dataset.py --dataset kfall --causal-filter --output-root data/harmonized_causal
    python scripts/reevaluate_prediction_events.py --manifest data/harmonized_causal/manifest.parquet \\
        --cache-dir results/cv_prediction_cache_causal --out results/prediction_events_causal.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from cross_validate_prediction import (  # noqa: E402
    THRESHOLDS, _predict_probs, _probs_frame, build_or_load_window_cache,
)
from select_threshold_on_validation import _to_trials  # noqa: E402

from prediction.dataset import build_windows_manifest  # noqa: E402
from prediction.events import evaluate_event_level, select_threshold, sweep_thresholds, wilson_interval  # noqa: E402
from prediction.predict import load_prediction_model  # noqa: E402
from prediction.windowing import PredictionWindowingConfig  # noqa: E402
from shared.manifest import load_manifest  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
ARCH = "convlstm"


def _models(args) -> dict:
    rep = json.loads(Path(args.threshold_report).read_text())
    out = {"production": (Path(args.production_model), rep["subjects"]["val"], rep["subjects"]["test"],
                          rep["architectures"][ARCH]["selected_threshold"])}
    for k in range(5):
        fdir = Path(args.cv_dir) / f"fold_{k}"
        r = json.loads((fdir / f"{ARCH}_result.json").read_text())
        out[f"fold_{k}"] = (fdir / f"{ARCH}_model.pt", r["subjects"]["val"], r["subjects"]["test"],
                            r["threshold_selection"]["selected_threshold"])
    return out


def _as_dict(r) -> dict:
    return {"threshold": r.threshold, "fall": [r.n_fall_warned, r.n_fall_trials], "detection_rate": r.detection_rate,
            "detection_ci95": wilson_interval(r.n_fall_warned, r.n_fall_trials),
            "adl": [r.n_adl_false_alarm, r.n_adl_trials], "false_alarm_rate": r.false_alarm_rate,
            "false_alarm_ci95": wilson_interval(r.n_adl_false_alarm, r.n_adl_trials),
            "mean_lead_time_ms": r.mean_lead_time_ms, "median_lead_time_ms": r.median_lead_time_ms}


def _line(r: dict) -> str:
    lead = f"{r['mean_lead_time_ms']:.0f} / {r['median_lead_time_ms']:.0f} ms" if r["mean_lead_time_ms"] else "-"
    return (f"thr {r['threshold']:.2f}  warned {r['fall'][0]}/{r['fall'][1]} = {r['detection_rate']:.1%}  "
            f"FA {r['adl'][0]}/{r['adl'][1]} = {r['false_alarm_rate']:.1%}  lead mean/median {lead}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(REPO_ROOT / "data/harmonized/manifest.parquet"))
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / "results/cv_prediction_cache"))
    ap.add_argument("--production-model", default=str(REPO_ROOT / "results/prediction_model/convlstm_model.pt"))
    ap.add_argument("--threshold-report",
                    default=str(REPO_ROOT / "results/prediction_model/threshold_selection/threshold_selection_report.json"))
    ap.add_argument("--cv-dir", default=str(REPO_ROOT / "results/cv_prediction"))
    ap.add_argument("--max-false-alarm-rate", type=float, default=0.10)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/prediction_events.json"))
    args = ap.parse_args()

    cfg = PredictionWindowingConfig()
    windows_df = build_windows_manifest(load_manifest(args.manifest), config=cfg)
    windows = build_or_load_window_cache(windows_df, cfg, Path(args.cache_dir))
    windows_df["cache_row"] = np.arange(len(windows_df))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out: dict = {"manifest": args.manifest, "window_length_frames": cfg.window_length_samples,
                 "max_false_alarm_rate": args.max_false_alarm_rate, "models": {}}
    for name, (path, val_s, test_s, old_thr) in _models(args).items():
        model = load_prediction_model(path).to(device)
        trials = {}
        for split, subjects in (("val", val_s), ("test", test_s)):
            df = windows_df[windows_df["global_subject_id"].isin(subjects)].reset_index(drop=True)
            probs = _predict_probs(model, windows, df["cache_row"].to_numpy(), device)
            trials[split] = _to_trials(_probs_frame(df, probs, ARCH), ARCH)
        chosen, fallback = select_threshold(sweep_thresholds(trials["val"], THRESHOLDS), args.max_false_alarm_rate)
        test = evaluate_event_level(trials["test"], chosen.threshold)
        out["models"][name] = {"previous_threshold": old_thr, "used_fallback": fallback,
                               "val_at_selected": _as_dict(chosen), "test_locked": _as_dict(test)}
        print(f"{name:10s} (previous thr {old_thr})  VAL {_line(_as_dict(chosen))}", flush=True)
        print(f"{'':10s} {'':20s} TEST {_line(_as_dict(test))}", flush=True)

    folds = [out["models"][f"fold_{k}"]["test_locked"] for k in range(5)]
    w, n = sum(r["fall"][0] for r in folds), sum(r["fall"][1] for r in folds)
    fa, na = sum(r["adl"][0] for r in folds), sum(r["adl"][1] for r in folds)
    lead = float(np.average([r["mean_lead_time_ms"] for r in folds], weights=[r["fall"][0] for r in folds]))
    out["cv_pooled"] = {"fall": [w, n], "detection_rate": w / n, "detection_ci95": wilson_interval(w, n),
                        "adl": [fa, na], "false_alarm_rate": fa / na, "false_alarm_ci95": wilson_interval(fa, na),
                        "mean_lead_time_ms": lead,
                        "per_fold_detection_mean_sd": [float(np.mean([r["detection_rate"] for r in folds])),
                                                       float(np.std([r["detection_rate"] for r in folds], ddof=1))],
                        "per_fold_false_alarm_mean_sd": [float(np.mean([r["false_alarm_rate"] for r in folds])),
                                                         float(np.std([r["false_alarm_rate"] for r in folds], ddof=1))],
                        "per_fold_lead_mean_sd": [float(np.mean([r["mean_lead_time_ms"] for r in folds])),
                                                  float(np.std([r["mean_lead_time_ms"] for r in folds], ddof=1))]}
    p = out["cv_pooled"]
    print(f"\nCV pooled over 32 test subjects: warned {w}/{n} = {w / n:.1%} {p['detection_ci95']}  "
          f"FA {fa}/{na} = {fa / na:.1%} {p['false_alarm_ci95']}  mean lead {lead:.0f} ms")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
