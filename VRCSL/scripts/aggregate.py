"""Collect results/<dataset>/<preset>/seed*.json into mean +- std tables.

Outputs (in --out_dir):
  summary.csv                    one row per (dataset, preset)
  table_<group>_<dataset>.tex    LaTeX rows ready to paste into the paper
  conflict.csv, robustness.csv, kappa_bins.csv, per_class.csv
Example:
  python scripts/aggregate.py --results results --out_dir tables
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vrcsl.presets import GROUPS  # noqa: E402

LABELS = {
    "A0_backbone": "Baseline (backbone only)", "A1_rationale": "+ Rationale (as extra view)",
    "A2_concept": "+ Concept attention", "A3_symbolic": "+ Symbolic predicates",
    "A4_softhead": "+ Soft predicate head", "A5_full": "Full model (Choquet + $\\rho$)",
    "S1_choquet_no_rho": "Choquet, no $\\rho$", "S2_rho_meanfusion": "$\\rho$, mean fusion",
    "S3_rho_concat": "$\\rho$, concat fusion", "L_free": "$\\lambda$ free (Eq. 8 as written)",
    "L_normalized": "$\\lambda$ free, $\\mu/\\mu(M)$", "L_closed": "$\\lambda$ closed form",
}


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def fmt(m, s):
    return f"{m:.2f} $\\pm$ {s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out_dir", default="tables")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)

    runs = defaultdict(list)
    for f in Path(a.results).glob("*/*/seed*.json"):
        r = json.load(open(f))
        runs[(r["dataset"], r["preset"])].append(r)
    if not runs:
        print("no results found")
        return

    rows = []
    for (d, p), rs in sorted(runs.items()):
        row = {"dataset": d, "preset": p, "n_seeds": len(rs),
               "params_M": rs[0]["trainable_params"] / 1e6}
        for k in ("acc", "mf1", "wf1"):
            row[k], row[k + "_std"] = ms([r["test"][k] for r in rs])
        if "conflict" in rs[0]:
            for sub in ("conflict", "agree"):
                for k in ("acc", "mf1"):
                    row[f"{sub}_{k}"], row[f"{sub}_{k}_std"] = ms([r[sub].get(k) for r in rs])
            row["conflict_n"] = rs[0]["conflict"]["n"]
        if "conflict_extra" in rs[0]:
            for k in ("acc", "mf1"):
                row[f"conflict_extra_{k}"], row[f"conflict_extra_{k}_std"] = ms(
                    [r["conflict_extra"].get(k) for r in rs])
            row["conflict_extra_n"] = rs[0]["conflict_extra"]["n"]
        if "predicate_mae" in rs[0]:
            row["pred_mae"] = ms([r["predicate_mae"] for r in rs])[0]
        if "choquet_mu_full" in rs[0]:
            row["mu_full_mean"] = ms([r["choquet_mu_full"]["mean"] for r in rs])[0]
            row["mu_full_min"] = min(r["choquet_mu_full"]["min"] for r in rs)
            row["mu_full_max"] = max(r["choquet_mu_full"]["max"] for r in rs)
        rows.append(row)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "preset"), k))
    with open(out / "summary.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

    # LaTeX tables per group/dataset
    by = {(r["dataset"], r["preset"]): r for r in rows}
    datasets = sorted({r["dataset"] for r in rows})
    for g, presets in GROUPS.items():
        if g in ("all", "rebuttal"):
            continue
        for d in datasets:
            lines = []
            for p in presets:
                r = by.get((d, p))
                if r is None:
                    continue
                lines.append(f"{LABELS.get(p, p)} & {fmt(r['acc'], r['acc_std'])} & "
                             f"{fmt(r['mf1'], r['mf1_std'])} & {fmt(r['wf1'], r['wf1_std'])} \\\\")
            if lines:
                (out / f"table_{g}_{d}.tex").write_text("\n".join(lines) + "\n")

    # robustness / kappa / per-class
    with open(out / "robustness.csv", "w") as f:
        f.write("dataset,preset,corruption,acc,acc_std,mf1,mf1_std,clean_acc\n")
        for (d, p), rs in sorted(runs.items()):
            if "robustness" not in rs[0]:
                continue
            clean = ms([r["test"]["acc"] for r in rs])[0]
            for key in rs[0]["robustness"]:
                am, asd = ms([r["robustness"][key]["acc"] for r in rs])
                fm, fsd = ms([r["robustness"][key]["mf1"] for r in rs])
                f.write(f"{d},{p},{key},{am:.2f},{asd:.2f},{fm:.2f},{fsd:.2f},{clean:.2f}\n")
    with open(out / "kappa_bins.csv", "w") as f:
        f.write("dataset,preset,bin,n,acc,mean_rho\n")
        for (d, p), rs in sorted(runs.items()):
            for b in rs[0]["kappa_bins"]:
                acc = ms([r["kappa_bins"][b]["acc"] for r in rs])[0]
                rho = ms([r["kappa_bins"][b]["mean_rho"] for r in rs])[0]
                f.write(f"{d},{p},{b},{rs[0]['kappa_bins'][b]['n']},{acc:.2f},{rho:.3f}\n")
    with open(out / "per_class.csv", "w") as f:
        f.write("dataset,preset,class,f1,f1_std\n")
        for (d, p), rs in sorted(runs.items()):
            for ci, cname in enumerate(rs[0]["class_names"]):
                m, s = ms([r["test"]["per_class_f1"][ci] for r in rs])
                f.write(f"{d},{p},{cname},{m:.2f},{s:.2f}\n")

    print(f"{'dataset':10s} {'preset':20s} {'n':>2s} {'Acc':>14s} {'mF1':>14s} {'WF1':>14s}")
    for r in rows:
        print(f"{r['dataset']:10s} {r['preset']:20s} {r['n_seeds']:2d} "
              f"{r['acc']:6.2f}+-{r['acc_std']:4.2f} {r['mf1']:6.2f}+-{r['mf1_std']:4.2f} "
              f"{r['wf1']:6.2f}+-{r['wf1_std']:4.2f}")
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
