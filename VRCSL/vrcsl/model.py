"""VRCSL neural stream, Choquet fusion and predicate-gated coupling (Sec. 3.2-3.3).

Every component can be switched off so that the additive ablation (Table 4),
the split ablation requested by reviewers (Choquet vs. contradiction), and the
masking / lambda-normalisation ablations all run from the same class.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .symbolic import RHO_PREDICATES

N_PRED = 11


@dataclass
class ModelConfig:
    d_in: int = 512
    hidden: int = 256
    heads: int = 4
    dropout: float = 0.5
    num_classes: int = 4
    use_rationale: bool = True        # x_r as third source
    use_concept_attn: bool = True     # Eq. 7
    fusion: str = "choquet"           # choquet | mean | concat | max
    lambda_mode: str = "closed_form"  # free (paper Eq.8 as written) | normalized | closed_form
    use_symbolic: bool = True         # predicate gating (Eq. 13)
    use_soft_head: bool = True        # Eqs. 11-12 + distillation
    use_rho: bool = True              # keep p8..p11 (rationale-evidence contradiction)
    pred_mask_rate: float = 0.10      # Sec. 3.3, fraction of samples whose p is zeroed

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Sugeno lambda-measure
# --------------------------------------------------------------------------
def solve_lambda_closed_form(g):
    """Unique root in (-1, inf)\\{0} of prod_j(1+lam g_j) = 1+lam for 3 sources.

    Reduces to  a lam^2 + b lam + c = 0  with
      a = g1 g2 g3, b = g1g2+g1g3+g2g3, c = g1+g2+g3-1.
    The admissible root is always (-b + sqrt(b^2-4ac)) / (2a); we use the
    numerically stable equivalent  -2c / (b + sqrt(b^2-4ac)).
    g : (B, 3) in (0,1). Returns (B,).
    """
    g1, g2, g3 = g.unbind(-1)
    a = g1 * g2 * g3
    b = g1 * g2 + g1 * g3 + g2 * g3
    c = g1 + g2 + g3 - 1.0
    disc = (b * b - 4.0 * a * c).clamp_min(1e-12)
    return -2.0 * c / (b + disc.sqrt())


def sugeno_measure(g, lam, subsets_mask):
    """mu(S) = (prod_{j in S}(1+lam g_j) - 1)/lam, additive limit when lam->0.

    g            : (B, H, 3) densities broadcast per latent dim (or (B,1,3))
    lam          : (B, 1) or (B, H)
    subsets_mask : (..., 3) float {0,1} membership of each source in S
    returns mu   : broadcast over leading dims of subsets_mask
    """
    lam = lam.unsqueeze(-1)  # (..., 1)
    terms = torch.where(subsets_mask > 0, 1.0 + lam * g, torch.ones_like(g))
    prod = terms.prod(-1)
    lam_s = lam.squeeze(-1)
    additive = (g * subsets_mask).sum(-1)
    small = lam_s.abs() < 1e-4
    safe_lam = torch.where(small, torch.ones_like(lam_s), lam_s)
    mu = (prod - 1.0) / safe_lam
    return torch.where(small, additive, mu)


class ChoquetFusion(nn.Module):
    """Per-dimension discrete Choquet integral over (h_t, h_v, h_r) (Eq. 9)."""

    def __init__(self, hidden, lambda_mode="closed_form"):
        super().__init__()
        self.lambda_mode = lambda_mode
        self.density = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, 4))  # 3 densities + z_lambda
        self.last_mu_full = None

    def forward(self, hs):  # hs: (B, 3, H)
        Bsz, M, H = hs.shape
        out = self.density(hs.reshape(Bsz, M * H))
        g = torch.sigmoid(out[:, :3]).clamp(1e-4, 1 - 1e-4)        # (B,3)
        if self.lambda_mode == "closed_form":
            lam = solve_lambda_closed_form(g)
        else:
            lam = F.softplus(out[:, 3]) - 1.0 + 1e-4                 # (-1, inf), paper Eq.
        lam = lam.unsqueeze(1)                                       # (B,1)

        x = hs.transpose(1, 2)                                       # (B,H,3)
        xs, order = torch.sort(x, dim=-1)                            # ascending
        # A_(k) = sources with value >= x_(k) -> indices order[..., k:]
        gH = g.unsqueeze(1).expand(Bsz, H, 3)
        masks = []
        for k in range(3):
            m = torch.zeros_like(x)
            m.scatter_(-1, order[..., k:], 1.0)
            masks.append(m)
        masks = torch.stack(masks, dim=2)                            # (B,H,3k,3src)
        mu = sugeno_measure(gH.unsqueeze(2).expand_as(masks),
                            lam.unsqueeze(-1).expand(Bsz, H, 3), masks)  # (B,H,3)
        if self.lambda_mode == "normalized":
            full = torch.ones(Bsz, 1, 3, device=hs.device)
            mu_full = sugeno_measure(g.unsqueeze(1), lam, full)      # (B,1)
            mu = mu / mu_full.unsqueeze(-1).clamp_min(1e-6)
        with torch.no_grad():
            full = torch.ones(Bsz, 1, 3, device=hs.device)
            self.last_mu_full = sugeno_measure(g.unsqueeze(1), lam, full).squeeze(1)
            self.last_g, self.last_lam = g.detach(), lam.detach().squeeze(1)
        prev = torch.cat([torch.zeros_like(xs[..., :1]), xs[..., :-1]], dim=-1)
        return ((xs - prev) * mu).sum(-1)                            # (B,H)


class VRCSL(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H, d = cfg.hidden, cfg.d_in
        srcs = ["t", "v"] + (["r"] if cfg.use_rationale else [])
        self.srcs = srcs
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, H), nn.GELU(),
                                                    nn.LayerNorm(H), nn.Dropout(cfg.dropout))
                                   for m in srcs})
        # NB: Eq.5 writes Drop(LN(GELU(Wx))); the order above matches it.
        if cfg.use_concept_attn:
            self.c_proj = nn.Linear(d, H)
            self.mha = nn.MultiheadAttention(H, cfg.heads, dropout=0.1, batch_first=True)
            self.ctx_ln = nn.LayerNorm(H)
        if cfg.fusion == "choquet":
            if len(srcs) != 3:
                raise ValueError("Choquet fusion with closed-form lambda needs 3 sources")
            self.fuser = ChoquetFusion(H, cfg.lambda_mode)
        elif cfg.fusion == "concat":
            self.fuser = nn.Linear(len(srcs) * H, H)
        self.fuse_ln = nn.LayerNorm(H)
        if cfg.use_symbolic:
            if cfg.use_soft_head:
                self.pred_head = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, N_PRED))
                self.alpha = nn.Parameter(torch.zeros(N_PRED))
            self.Wg = nn.Linear(N_PRED, H)
            self.Wa = nn.Linear(N_PRED, H, bias=False)
            self.logic_ln = nn.LayerNorm(H)
            pm = torch.ones(N_PRED)
            if not cfg.use_rho:
                pm[RHO_PREDICATES] = 0.0
            self.register_buffer("pred_keep", pm)
        self.cls = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(H, cfg.num_classes))

    def forward(self, x_t, x_v, x_r, c, c_empty, p_sym):
        cfg = self.cfg
        h = {"t": self.proj["t"](x_t), "v": self.proj["v"](x_v)}
        if cfg.use_rationale:
            h["r"] = self.proj["r"](x_r)
        hs = torch.stack([h[m] for m in self.srcs], dim=1)          # (B,M,H)

        if cfg.fusion == "choquet":
            fused = self.fuser(hs)
        elif cfg.fusion == "mean":
            fused = hs.mean(1)
        elif cfg.fusion == "max":
            fused = hs.max(1).values
        elif cfg.fusion == "concat":
            fused = self.fuser(hs.flatten(1))
        else:
            raise ValueError(cfg.fusion)
        z = self.fuse_ln(fused)

        if cfg.use_concept_attn:
            q = 0.5 * (h["t"] + h["v"])
            Hc = self.c_proj(c)
            mask = c_empty.clone()
            all_empty = mask.all(1)
            mask[all_empty, 0] = False                               # avoid NaN rows
            att, _ = self.mha(q.unsqueeze(1), Hc, Hc, key_padding_mask=mask)
            h_ctx = self.ctx_ln(q + att.squeeze(1))
            z = z + h_ctx                                            # Eq. 10

        out = {"h": z}
        if cfg.use_symbolic:
            p_sym = p_sym * self.pred_keep
            if cfg.use_soft_head:
                p_soft = torch.sigmoid(self.pred_head(z)) * self.pred_keep
                a = torch.sigmoid(self.alpha)
                p = (1 - a) * p_sym + a * p_soft                     # Eq. 12
                out["p_soft"] = p_soft
            else:
                p = p_sym
            if self.training and cfg.pred_mask_rate > 0:
                keep = (torch.rand(p.size(0), 1, device=p.device) >= cfg.pred_mask_rate).float()
                p = p * keep
            z = self.logic_ln(z * torch.sigmoid(self.Wg(p)) + self.Wa(p))  # Eq. 13
            out["p"] = p
        out["logits"] = self.cls(z)
        return out


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
