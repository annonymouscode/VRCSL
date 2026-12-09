"""Cached-feature dataset. Everything downstream of CLIP runs on this cache, so a
full training run takes seconds-to-minutes and dozens of runs fit on one GPU.

Cache format (torch.save dict), produced by scripts/encode_clip.py:
  ids          list[str]
  x_t, x_v, x_r  (N, d) float      CLIP text / image / rationale embeddings
  c            (N, K, d) float     CLIP embeddings of the K concept phrases
  c_empty      (N, K) bool         empty concept slot (n_k = 1)
  tau          (N,) long  {-1,0,1} parsed attribution (image / balanced / text)
  nu           (N,) long  {0,1}    attribution explicitly present
  y            (N,) long           class index
  split        (N,) long  0/1/2    train / val / test
  y_text, y_image (N,) long        per-modality labels, -1 if unavailable
  class_names  list[str]
  damage_idx, support_idx  list[int]  concept slots of each group
"""
from __future__ import annotations

import torch

SPLITS = {"train": 0, "val": 1, "test": 2, "conflict_test": 3}


class FeatureBank:
    def __init__(self, path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = {k: d[k] for k in ("ids", "class_names", "damage_idx", "support_idx")}
        self.t = {}
        for k in ("x_t", "x_v", "x_r", "c", "c_empty", "tau", "nu", "y", "split",
                  "y_text", "y_image"):
            v = d.get(k)
            if v is None and k in ("y_text", "y_image"):
                v = torch.full_like(d["y"], -1)
            self.t[k] = v.to(device)
        self.t["x_t"], self.t["x_v"], self.t["x_r"], self.t["c"] = (
            self.t[k].float() for k in ("x_t", "x_v", "x_r", "c"))
        self.device = device

    @property
    def class_names(self):
        return self.meta["class_names"]

    @property
    def damage_idx(self):
        return self.meta["damage_idx"]

    @property
    def support_idx(self):
        return self.meta["support_idx"]

    def index(self, split):
        return torch.nonzero(self.t["split"] == SPLITS[split]).squeeze(1)

    def take(self, idx, **override):
        out = {k: v[idx] for k, v in self.t.items()}
        out.update(override)
        return out


# ---------------------------------------------------------------------------
# Noise injection for the robustness study (rebuttal C3)
# ---------------------------------------------------------------------------
def corrupt(batch, kind, rate, generator):
    """Return a copy of `batch` with a fraction `rate` of samples corrupted.

    kind = "tau"       : reassign tau uniformly at random in {-1,0,1} (nu kept)
           "rationale" : replace rationale (x_r, tau, nu) by that of another post
           "concepts"  : replace concept set (c, c_empty) by that of another post
           "all"       : rationale + concepts from another post
    """
    b = {k: v.clone() for k, v in batch.items()}
    n = b["y"].numel()
    dev = b["y"].device
    sel = torch.rand(n, generator=generator, device="cpu").to(dev) < rate
    if sel.sum() == 0:
        return b
    perm = torch.randperm(n, generator=generator, device="cpu").to(dev)
    if kind == "tau":
        new = torch.randint(-1, 2, (n,), generator=generator, device="cpu").to(dev)
        b["tau"] = torch.where(sel, new, b["tau"])
    if kind in ("rationale", "all"):
        for k in ("x_r", "tau", "nu"):
            src = batch[k][perm]
            m = sel.view(-1, *([1] * (src.dim() - 1)))
            b[k] = torch.where(m, src, b[k])
    if kind in ("concepts", "all"):
        for k in ("c", "c_empty"):
            src = batch[k][perm]
            m = sel.view(-1, *([1] * (src.dim() - 1)))
            b[k] = torch.where(m, src, b[k])
    return b
