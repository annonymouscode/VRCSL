"""Rationale / predicate quality (rebuttal 3D0F-4, C2).

1. Parse statistics: parse-failure and abstention (nu=0) rates, empty slots.
2. Attribution accuracy against a reference built from per-modality labels:
     text humanitarian & image not  -> text-led (+1)
     image humanitarian & text not  -> image-led (-1)
     both humanitarian, same class  -> joint (0)
   (posts where both are non-humanitarian, or classes differ, are skipped)
3. AUC of predicates p2 (text-only damage) / p3 (image-only damage) / p4
   against labels derived from the per-modality damage annotations.
4. Exports a random sample for manual concept-relevance annotation.

  python scripts/analyze_rationales.py --features cache/crisismmd.pt \
      --rationales data/crisismmd/rationales --posts data/crisismmd/posts.csv \
      --none_class not_humanitarian --damage_class infrastructure_and_utility_damage
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vrcsl.data import FeatureBank  # noqa: E402
from vrcsl.symbolic import concept_cosines, fit_calibration, symbolic_predicates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--rationales", default="")
    ap.add_argument("--posts", default="")
    ap.add_argument("--none_class", default="not_humanitarian")
    ap.add_argument("--damage_class", default="infrastructure_and_utility_damage")
    ap.add_argument("--gamma", type=float, default=4.0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_annotate", type=int, default=200)
    ap.add_argument("--out", default="tables/rationale_quality.json")
    a = ap.parse_args()
    res = {}

    if a.rationales:
        recs = [json.loads(l) for f in glob.glob(str(Path(a.rationales) / "*.jsonl"))
                for l in open(f) if l.strip()]
        n = len(recs)
        res["parse"] = {
            "posts": n,
            "json_parse_fail_rate": 1 - sum(r.get("parse_ok", True) for r in recs) / n,
            "abstention_rate_nu0": 1 - sum(r["nu"] for r in recs) / n,
            "attribution_dist": pd.Series([r.get("attribution") for r in recs]).value_counts(
                dropna=False).to_dict(),
            "empty_damage_slot_rate": float(np.mean([c == "" for r in recs for c in r["damage_concepts"]])),
            "empty_support_slot_rate": float(np.mean([c == "" for r in recs for c in r["support_concepts"]])),
        }
        res["parse"]["attribution_dist"] = {str(k): int(v) for k, v in res["parse"]["attribution_dist"].items()}
        print("parse stats:", res["parse"])

    bank = FeatureBank(a.features)
    cn = bank.class_names
    none_i = cn.index(a.none_class) if a.none_class in cn else None
    dmg_i = cn.index(a.damage_class) if a.damage_class in cn else None
    b = bank.take(bank.index(a.split))
    yt, yi = b["y_text"], b["y_image"]
    has = (yt >= 0) & (yi >= 0)
    if has.any() and none_i is not None:
        th, ih = yt != none_i, yi != none_i
        ref = torch.full_like(yt, 99)
        ref[has & th & ~ih] = 1
        ref[has & ih & ~th] = -1
        ref[has & th & ih & (yt == yi)] = 0
        ok = (ref != 99) & (b["nu"] == 1)
        acc = (b["tau"][ok] == ref[ok]).float().mean().item() if ok.any() else float("nan")
        cm = pd.crosstab(pd.Series(ref[ok].numpy(), name="reference"),
                         pd.Series(b["tau"][ok].numpy(), name="vlm_tau"))
        res["attribution"] = {"n": int(ok.sum()), "accuracy": acc,
                              "confusion": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                                            for k, v in cm.to_dict().items()}}
        print(f"attribution accuracy vs per-modality labels: {acc:.3f} on {int(ok.sum())} posts")
        print(cm)
    else:
        print("no per-modality labels -> attribution accuracy skipped")

    tr = bank.take(bank.index("train"))
    ct, cv = concept_cosines(tr["x_t"], tr["x_v"], tr["c"], tr["c_empty"])
    calib = fit_calibration(ct, cv, tr["c_empty"], bank.damage_idx, bank.support_idx)
    ct, cv = concept_cosines(b["x_t"], b["x_v"], b["c"], b["c_empty"])
    p = symbolic_predicates(ct, cv, b["c_empty"], b["tau"], b["nu"], calib,
                            bank.damage_idx, bank.support_idx, gamma=a.gamma)
    if has.any() and dmg_i is not None:
        td, idm = (yt == dmg_i), (yi == dmg_i)
        targets = {"p1_dmg_both": td & idm, "p2_dmg_text_only": td & ~idm,
                   "p3_dmg_image_only": idm & ~td, "p4_dmg_disagree": td ^ idm}
        res["predicate_auc"] = {}
        for j, (name, t) in enumerate(targets.items()):
            t = t[has]
            if 0 < t.sum() < t.numel():
                res["predicate_auc"][name] = roc_auc_score(t.numpy(), p[has][:, j].numpy())
        print("predicate AUC:", res["predicate_auc"])

    if a.posts and a.rationales:
        posts = pd.read_csv(a.posts)
        posts["id"] = posts["id"].astype(str)
        rmap = {str(r["id"]): r for r in recs}
        smp = posts[posts["id"].isin(rmap)].sample(min(a.n_annotate, len(posts)), random_state=0)
        rows = []
        for _, r in smp.iterrows():
            rr = rmap[r["id"]]
            for kind in ("damage_concepts", "support_concepts"):
                for c in rr[kind]:
                    if c:
                        rows.append({"id": r["id"], "text": r["text"], "image_path": r["image_path"],
                                     "concept_type": kind, "concept": c,
                                     "attribution": rr.get("attribution"),
                                     "relevant_annotator1(0/1)": "", "relevant_annotator2(0/1)": ""})
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(Path(a.out).with_name("concept_annotation_sheet.csv"), index=False)
        print("annotation sheet written")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("saved", a.out)


if __name__ == "__main__":
    main()
