"""Train + evaluate one (dataset, preset, seed) run on cached CLIP features.

Writes  <out_dir>/<dataset>/<preset>/seed<k>.json  containing:
  - test metrics (Acc, macro-F1, weighted-F1, per-class F1, confusion matrix)
  - conflict-subset metrics (posts whose text and image labels disagree)
  - kappa-binned accuracy
  - robustness under rationale / concept / tau corruption
  - predicate fidelity (MAE between soft head and symbolic predicates)
  - Choquet diagnostics (mu(M) statistics -> shows Eq. 8 normalisation issue)

Usage:
  python -m vrcsl.train --features cache/crisismmd.pt --dataset crisismmd \
      --preset A5_full --seed 0 --out results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import FeatureBank, corrupt
from .model import VRCSL, ModelConfig, count_trainable
from .presets import PRESETS
from .symbolic import concept_cosines, fit_calibration, symbolic_predicates


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def focal_loss_soft(logits, target_probs, gamma=2.0):
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    return -(target_probs * (1 - p).pow(gamma) * logp).sum(-1).mean()


class SymbolicStream:
    """Wraps calibration (fit on train) + predicate computation."""

    def __init__(self, bank, gamma):
        self.bank, self.gamma = bank, gamma
        tr = bank.take(bank.index("train"))
        ct, cv = concept_cosines(tr["x_t"], tr["x_v"], tr["c"], tr["c_empty"])
        self.calib = fit_calibration(ct, cv, tr["c_empty"], bank.damage_idx, bank.support_idx)

    def __call__(self, b, aux=False):
        ct, cv = concept_cosines(b["x_t"], b["x_v"], b["c"], b["c_empty"])
        return symbolic_predicates(ct, cv, b["c_empty"], b["tau"], b["nu"], self.calib,
                                   self.bank.damage_idx, self.bank.support_idx,
                                   gamma=self.gamma, return_aux=aux)


@torch.no_grad()
def predict(model, sym, batch, bs=1024):
    model.eval()
    n = batch["y"].numel()
    logits, psoft, psym_all, aux_all = [], [], [], []
    for i in range(0, n, bs):
        b = {k: v[i:i + bs] for k, v in batch.items()}
        p, aux = sym(b, aux=True)
        o = model(b["x_t"], b["x_v"], b["x_r"], b["c"], b["c_empty"], p)
        logits.append(o["logits"])
        psym_all.append(p)
        aux_all.append(aux)
        if "p_soft" in o:
            psoft.append(o["p_soft"])
    out = {"logits": torch.cat(logits), "p_sym": torch.cat(psym_all),
           "kappa": torch.cat([a["kappa"] for a in aux_all]),
           "rho": torch.cat([a["rho"] for a in aux_all])}
    if psoft:
        out["p_soft"] = torch.cat(psoft)
    return out


def metrics(y, pred, n_cls):
    keep = y >= 0
    y, pred = y[keep].cpu().numpy(), pred[keep].cpu().numpy()
    if len(y) == 0:
        return {"n": 0}
    labels = list(range(n_cls))
    return {
        "n": int(len(y)),
        "acc": 100 * accuracy_score(y, pred),
        "mf1": 100 * f1_score(y, pred, average="macro", labels=labels, zero_division=0),
        "wf1": 100 * f1_score(y, pred, average="weighted", labels=labels, zero_division=0),
        "per_class_f1": (100 * f1_score(y, pred, average=None, labels=labels,
                                        zero_division=0)).tolist(),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def run(args):
    set_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    bank = FeatureBank(args.features, device=dev)
    mcfg_over, targ_over = PRESETS[args.preset]
    for k, v in targ_over.items():
        setattr(args, k, v)
    mcfg = ModelConfig(d_in=bank.t["x_t"].shape[1], hidden=args.hidden, heads=args.heads,
                       dropout=args.dropout, num_classes=len(bank.class_names), **mcfg_over)
    model = VRCSL(mcfg).to(dev)
    sym = SymbolicStream(bank, args.gamma)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    tr_idx, va_idx, te_idx = bank.index("train"), bank.index("val"), bank.index("test")
    train = bank.take(tr_idx)
    val, test = bank.take(va_idx), bank.take(te_idx)
    # p_sym of the clean training set is fixed (parameter-free) -> precompute
    train["p_sym"] = sym(train)
    C = mcfg.num_classes
    use_soft = mcfg.use_symbolic and mcfg.use_soft_head

    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(tr_idx.numel(), device=dev)
        tot = 0.0
        for i in range(0, perm.numel(), args.bs):
            j = perm[i:i + args.bs]
            b = {k: v[j] for k, v in train.items()}
            y1 = F.one_hot(b["y"], C).float()
            xs = [b["x_t"], b["x_v"], b["x_r"], b["c"]]
            psym = b["p_sym"]
            cempty = b["c_empty"]
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                lam = max(lam, 1 - lam)
                pi = torch.randperm(j.numel(), device=dev)
                xs = [lam * x + (1 - lam) * x[pi] for x in xs]
                psym = lam * psym + (1 - lam) * psym[pi]
                y1 = lam * y1 + (1 - lam) * y1[pi]
                cempty = cempty & cempty[pi]
            o = model(*xs, cempty, psym)
            loss = focal_loss_soft(o["logits"], y1, args.focal_gamma)
            if use_soft:
                target = (psym * model.pred_keep).detach()          # sg(p_sym)
                loss = loss + args.beta * F.binary_cross_entropy(
                    o["p_soft"].clamp(1e-6, 1 - 1e-6), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * j.numel()
        vp = predict(model, sym, val)
        vm = metrics(val["y"], vp["logits"].argmax(-1), C)
        history.append({"epoch": ep, "loss": tot / perm.numel(), "val_mf1": vm["mf1"],
                        "val_acc": vm["acc"]})
        if vm["mf1"] > best:
            best, bad = vm["mf1"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # ------------------------------------------------------------ evaluation
    res = {"dataset": args.dataset, "preset": args.preset, "seed": args.seed,
           "model_cfg": mcfg.to_dict(), "args": {k: v for k, v in vars(args).items()},
           "trainable_params": count_trainable(model), "train_time_s": train_time,
           "epochs_run": len(history), "best_val_mf1": best, "history": history,
           "class_names": bank.class_names}
    tp = predict(model, sym, test)
    pred = tp["logits"].argmax(-1)
    res["test"] = metrics(test["y"], pred, C)

    # conflict subset: text label != image label (needs per-modality labels)
    yt, yi = test["y_text"], test["y_image"]
    has = (yt >= 0) & (yi >= 0)
    if has.any():
        conf, agree = has & (yt != yi), has & (yt == yi)
        res["conflict"] = metrics(test["y"][conf], pred[conf], C)
        res["agree"] = metrics(test["y"][agree], pred[agree], C)

    # extra conflicting test posts (CrisisMMD agreed-split training, see prepare_posts.py)
    ct_idx = bank.index("conflict_test")
    if ct_idx.numel():
        ctb = bank.take(ct_idx)
        cpred = predict(model, sym, ctb)["logits"].argmax(-1)
        # strict subset: both modality labels inside the 4 classes AND different
        strict = (ctb["y_text"] >= 0) & (ctb["y_image"] >= 0) & (ctb["y_text"] != ctb["y_image"])
        res["conflict_extra"] = metrics(ctb["y"][strict], cpred[strict], C)
        res["conflict_extra_vs_text_label"] = metrics(ctb["y_text"][strict], cpred[strict], C)
        res["conflict_extra_vs_image_label"] = metrics(ctb["y_image"][strict], cpred[strict], C)
        either = (cpred == ctb["y_text"]) | (cpred == ctb["y_image"])
        res["conflict_extra_matches_either"] = float(100 * either[strict].float().mean()) if strict.any() else None
        res["conflict_extra_all"] = metrics(ctb["y"], cpred, C)   # all disagreeing posts

    # kappa-binned accuracy (rationale-evidence disagreement)
    kb = {}
    edges = [0.0, 0.25, 0.5, 0.75, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (tp["kappa"] >= lo) & (tp["kappa"] < hi)
        kb[f"{lo:.2f}-{min(hi, 1):.2f}"] = {
            "n": int(m.sum()),
            "acc": float(100 * (pred[m] == test["y"][m]).float().mean()) if m.any() else None,
            "mean_rho": float(tp["rho"][m].mean()) if m.any() else None}
    res["kappa_bins"] = kb

    if "p_soft" in tp:
        keep = model.pred_keep.bool()
        res["predicate_mae"] = float((tp["p_soft"][:, keep] - tp["p_sym"][:, keep]).abs().mean())

    if mcfg.fusion == "choquet":
        model.eval()
        with torch.no_grad():
            h = torch.stack([model.proj[m](test[f"x_{m}"]) for m in model.srcs], 1)
            model.fuser(h)
            mu_full = model.fuser.last_mu_full
            res["choquet_mu_full"] = {"mean": float(mu_full.mean()), "std": float(mu_full.std()),
                                      "min": float(mu_full.min()), "max": float(mu_full.max())}
            res["choquet_mu_full"]["note"] = (
                "raw mu(M) before division (forward divides by it)"
                if mcfg.lambda_mode == "normalized" else "mu(M) used in forward")
            res["choquet_mean_densities"] = model.fuser.last_g.mean(0).tolist()

    # robustness: corrupt rationale / concepts at test time
    if not args.no_robustness:
        rob = {}
        g = torch.Generator().manual_seed(1234 + args.seed)
        for kind in ("tau", "rationale", "concepts", "all"):
            for rate in (0.1, 0.3, 0.5, 1.0):
                cb = corrupt(test, kind, rate, g)
                cp = predict(model, sym, cb)["logits"].argmax(-1)
                m = metrics(test["y"], cp, C)
                rob[f"{kind}@{rate}"] = {"acc": m["acc"], "mf1": m["mf1"]}
        res["robustness"] = rob

    out = Path(args.out) / args.dataset / args.preset
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{args.seed}.json", "w") as f:
        json.dump(res, f, indent=1)
    if args.save_model:
        torch.save({"state": best_state, "cfg": mcfg.to_dict(), "calib": sym.calib},
                   out / f"seed{args.seed}.pt")
    t = res["test"]
    print(f"[{args.dataset}|{args.preset}|s{args.seed}] acc {t['acc']:.2f} mF1 {t['mf1']:.2f} "
          f"wF1 {t['wf1']:.2f} | params {res['trainable_params']/1e6:.2f}M | "
          f"{len(history)} ep {train_time:.0f}s")
    return res


def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--preset", default="A5_full", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.5, help="distillation weight (Eq. 14)")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=4.0, help="comparison sharpness (Eq. 3)")
    ap.add_argument("--mixup", type=float, default=0.2, help="Beta(a,a) mixup; 0 = off")
    ap.add_argument("--no_robustness", action="store_true")
    ap.add_argument("--save_model", action="store_true")
    return ap


if __name__ == "__main__":
    run(get_parser().parse_args())
