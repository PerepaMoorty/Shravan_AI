"""Sensitivity of the KFall pre-impact headline numbers to the alarm rule.

Inference-free: reads per-window probabilities already saved by
`select_threshold_on_validation.py` (production model, val + locked test) and
`cross_validate_prediction.py` (5 CV folds, test subjects only).

Three rules, all at the probability threshold the pipeline selected:

  as_published  a window is eligible if it STARTS before the impact; lead time
                is measured from the window's start (prediction.events today).
  label_rule    a window is eligible only if it ENDS at or before the impact,
                matching how `pre_impact` training labels are built
                (prediction.labelers.onset_impact_label); lead still from start.
  real_time     same eligibility as label_rule, but lead time is measured from
                the window's END: a streaming system can only raise the alarm
                once the whole 1.0 s window has arrived.

False-alarm rates do not depend on the rule (ADL trials have no impact).
For the production model the threshold is also re-selected on the validation
subjects under each rule, with the same pre-registered selection rule.

Run from architecture/ShravanAI:
    python scripts/alarm_rule_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.events import wilson_interval
from prediction.windowing import PredictionWindowingConfig

KEY = ["dataset", "subject_id", "activity_code", "trial_id"]
RULES = ("as_published", "label_rule", "real_time")


def trials_from(df: pd.DataFrame, proba_col: str) -> list[tuple]:
    """-> list of (start_frames, proba, impact_frame or None)."""
    out = []
    for _, g in df.groupby(KEY, sort=False):
        g = g.sort_values("start_frame")
        imp = g["fall_impact_frame"].iloc[0]
        out.append((g["start_frame"].to_numpy(), g[proba_col].to_numpy(),
                    None if pd.isna(imp) else int(imp)))
    return out


def evaluate(trials, thr: float, rule: str, L: int, hz: float = 100.0) -> dict:
    n_fall = n_warn = n_adl = n_fa = 0
    leads = []
    for starts, p, imp in trials:
        mask = p >= thr
        if imp is None:
            n_adl += 1
            n_fa += bool(mask.any())
            continue
        n_fall += 1
        if rule == "as_published":
            mask &= starts < imp
        else:
            mask &= starts + L <= imp
        if mask.any():
            n_warn += 1
            first = int(starts[mask].min())
            ref = first + L if rule == "real_time" else first
            leads.append((imp - ref) / hz * 1000.0)
    return {
        "threshold": thr,
        "fall": [n_warn, n_fall], "detection_rate": n_warn / n_fall if n_fall else None,
        "detection_ci95": wilson_interval(n_warn, n_fall),
        "adl": [n_fa, n_adl], "false_alarm_rate": n_fa / n_adl if n_adl else None,
        "mean_lead_ms": float(np.mean(leads)) if leads else None,
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "share_lead_under_300ms": float(np.mean(np.array(leads) < 300)) if leads else None,
    }


def select_on_val(val_trials, rule, L, cap, grid) -> float:
    """Same pre-registered rule as prediction.events.select_threshold."""
    res = [evaluate(val_trials, t, rule, L) for t in grid]
    ok = [r for r in res if r["false_alarm_rate"] <= cap]
    if ok:
        return max(ok, key=lambda r: (r["detection_rate"], r["threshold"]))["threshold"]
    return min(res, key=lambda r: (r["false_alarm_rate"], -r["detection_rate"], -r["threshold"]))["threshold"]


def fmt(r: dict) -> str:
    return (f"thr {r['threshold']:.2f}  warned {r['fall'][0]}/{r['fall'][1]} = {r['detection_rate']:.1%}  "
            f"FA {r['adl'][0]}/{r['adl'][1]} = {r['false_alarm_rate']:.1%}  "
            f"lead mean {r['mean_lead_ms']:.0f} / median {r['median_lead_ms']:.0f} ms  "
            f"(<300 ms: {r['share_lead_under_300ms']:.0%})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="convlstm")
    ap.add_argument("--prod-probs", default="results/prediction_model/threshold_selection/window_probabilities.parquet")
    ap.add_argument("--prod-report", default="results/prediction_model/threshold_selection/threshold_selection_report.json")
    ap.add_argument("--cv-dir", default="results/cv_prediction")
    ap.add_argument("--out", default="results/alarm_rule_sensitivity.json")
    args = ap.parse_args()

    L = PredictionWindowingConfig().window_length_samples
    col = f"{args.arch}__proba_pre_impact"
    out: dict = {"window_length_samples": L}

    # ---- production model: val-selected threshold, locked test
    rep = json.loads(Path(args.prod_report).read_text())
    cap = rep["protocol"]["max_false_alarm_rate"]
    lo, hi, step = rep["protocol"]["threshold_grid"]
    grid = [round(t, 4) for t in np.arange(lo, hi + step / 2, step)]
    published_thr = rep["architectures"][args.arch]["selected_threshold"]
    p = pd.read_parquet(args.prod_probs)
    val, test = trials_from(p[p.split == "val"], col), trials_from(p[p.split == "test"], col)
    out["production"] = {}
    print(f"=== production {args.arch}: locked test (published threshold {published_thr}) ===")
    for rule in RULES:
        r_fixed = evaluate(test, published_thr, rule, L)
        thr = select_on_val(val, rule, L, cap, grid)
        r_resel = evaluate(test, thr, rule, L)
        out["production"][rule] = {"published_threshold": r_fixed, "reselected_on_val": r_resel}
        print(f"  {rule:13s} {fmt(r_fixed)}")
        if thr != published_thr:
            print(f"  {'':13s} re-selected on val -> {fmt(r_resel)}")

    # ---- CV folds: each fold's own threshold, pooled over all test subjects
    out["cv"] = {}
    print(f"\n=== CV {args.arch}: pooled over the 5 folds' test subjects (each fold at its own threshold) ===")
    fold_trials = []
    for k in range(5):
        fdir = Path(args.cv_dir) / f"fold_{k}"
        thr = json.loads((fdir / f"{args.arch}_result.json").read_text())["threshold_selection"]["selected_threshold"]
        fold_trials.append((float(thr), trials_from(pd.read_parquet(fdir / f"{args.arch}_test_probabilities.parquet"), col)))
    for rule in RULES:
        per = [evaluate(t, thr, rule, L) for thr, t in fold_trials]
        w = sum(r["fall"][0] for r in per)
        n = sum(r["fall"][1] for r in per)
        fa = sum(r["adl"][0] for r in per)
        na = sum(r["adl"][1] for r in per)
        lead_means = [r["mean_lead_ms"] for r in per]
        # pooled mean lead = warned-weighted mean of per-fold means
        pooled_lead = float(np.average(lead_means, weights=[r["fall"][0] for r in per]))
        out["cv"][rule] = {"per_fold": per, "pooled": {
            "fall": [w, n], "detection_rate": w / n, "detection_ci95": wilson_interval(w, n),
            "adl": [fa, na], "false_alarm_rate": fa / na, "mean_lead_ms": pooled_lead}}
        folds = ", ".join(f"{r['detection_rate']:.1%}" for r in per)
        print(f"  {rule:13s} warned {w}/{n} = {w / n:.1%}  FA {fa}/{na} = {fa / na:.1%}  mean lead {pooled_lead:.0f} ms"
              f"  (fold detection {folds})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
