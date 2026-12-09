"""Parameter-free fuzzy-symbolic stream (paper Sec. 3.1, Eqs. 1-4, Table 1).

All functions are pure tensor ops with no trainable parameters. The only
"fitted" quantities are the calibration statistics (mu, s) per concept group
and modality, estimated on the TRAINING split only (see `fit_calibration`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

PREDICATE_NAMES = [
    "p1_dmg_both",          # At AND Av
    "p2_dmg_text_only",     # At AND NOT Av
    "p3_dmg_image_only",    # Av AND NOT At
    "p4_dmg_disagree",      # At XOR Av
    "p5_imgdmg_and_support",  # Av AND B
    "p6_support_only",      # B AND NOT(At OR Av) AND NOT U
    "p7_no_evidence",       # U OR (NOT At AND NOT Av AND NOT B)
    "p8_dmg_both_reliable",   # p1 * rho
    "p9_dmg_both_unreliable", # p1 * (1 - rho)
    "p10_img_rationale_vs_text_evidence",  # [-tau]+ [delta]+
    "p11_txt_rationale_vs_img_evidence",   # [tau]+ [-delta]+
]
RHO_PREDICATES = [7, 8, 9, 10]  # 0-based indices of p8..p11 (depend on rationale/rho)

# ---- fuzzy operators (product t-norm family) -------------------------------
def f_and(a, b):
    return a * b

def f_or(a, b):
    return a + b - a * b

def f_not(a):
    return 1.0 - a

def f_xor(a, b):
    # a(1-b) + b(1-a): P(exactly one of two independent events)
    return a + b - 2.0 * a * b


def concept_cosines(x_t, x_v, c, c_empty):
    """Cosine similarity between each modality and each concept phrase.

    x_t, x_v : (B, d) CLIP embeddings
    c        : (B, K, d) CLIP embeddings of concept phrases
    c_empty  : (B, K) bool, True where the concept slot is empty
    returns cos_t, cos_v : (B, K)
    """
    xt = F.normalize(x_t, dim=-1).unsqueeze(1)
    xv = F.normalize(x_v, dim=-1).unsqueeze(1)
    cn = F.normalize(c, dim=-1)
    cos_t = (xt * cn).sum(-1)
    cos_v = (xv * cn).sum(-1)
    cos_t = cos_t.masked_fill(c_empty, 0.0)
    cos_v = cos_v.masked_fill(c_empty, 0.0)
    return cos_t, cos_v


@torch.no_grad()
def fit_calibration(cos_t, cos_v, c_empty, damage_idx, support_idx):
    """Eq. (1) statistics: mean/std per concept group g and modality m,
    computed over non-empty slots of the TRAINING split."""
    stats = {}
    for g, idx in (("D", damage_idx), ("S", support_idx)):
        valid = ~c_empty[:, idx]
        for m, cos in (("t", cos_t), ("v", cos_v)):
            vals = cos[:, idx][valid]
            mu = vals.mean().item() if vals.numel() else 0.0
            sd = vals.std().item() if vals.numel() > 1 else 1.0
            stats[f"{g}{m}"] = (mu, max(sd, 1e-6))
    return stats


def symbolic_predicates(cos_t, cos_v, c_empty, tau, nu, calib, damage_idx,
                        support_idx, gamma=4.0, return_aux=False):
    """Compute the 11 parameter-free predicates p_sym in [0,1]^11.

    tau : (B,) in {-1, 0, +1}  (image-led, balanced, text-led)
    nu  : (B,) in {0, 1}       (explicit attribution present)
    """
    dev = cos_t.device
    D = torch.as_tensor(damage_idx, device=dev)
    S = torch.as_tensor(support_idx, device=dev)

    def calibrate(cos, g, m):
        mu, sd = calib[f"{g}{m}"]
        return torch.sigmoid((cos - mu) / sd)

    e_t_D = calibrate(cos_t[:, D], "D", "t").masked_fill(c_empty[:, D], 0.0)
    e_v_D = calibrate(cos_v[:, D], "D", "v").masked_fill(c_empty[:, D], 0.0)
    e_t_S = calibrate(cos_t[:, S], "S", "t") * (~c_empty[:, S]).float()   # Eq. 2, (1 - n_k)

    At = e_t_D.max(dim=1).values
    Av = e_v_D.max(dim=1).values
    B = e_t_S.max(dim=1).values
    U = c_empty[:, S].all(dim=1).float()       # U = n3 AND n4 (all support slots empty)

    # Eq. (3)
    delta = torch.tanh(gamma * (At - Av))
    s = torch.tanh(gamma * torch.maximum((At - 0.5).abs(), (Av - 0.5).abs()))
    # Eq. (4)
    tau = tau.float()
    nu = nu.float()
    kappa = 0.5 * (tau - delta).abs()
    kappa = kappa.clamp(0.0, 1.0)
    rho = 0.5 + s * nu * (0.5 - kappa)

    p1 = f_and(At, Av)
    p2 = f_and(At, f_not(Av))
    p3 = f_and(Av, f_not(At))
    p4 = f_xor(At, Av)
    p5 = f_and(Av, B)
    p6 = f_and(f_and(B, f_not(f_or(At, Av))), f_not(U))
    p7 = f_or(U, f_and(f_and(f_not(At), f_not(Av)), f_not(B)))
    p8 = p1 * rho
    p9 = p1 * (1.0 - rho)
    p10 = F.relu(-tau) * F.relu(delta)
    p11 = F.relu(tau) * F.relu(-delta)
    p = torch.stack([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11], dim=1).clamp(0, 1)
    if return_aux:
        return p, dict(At=At, Av=Av, B=B, U=U, delta=delta, s=s, kappa=kappa, rho=rho)
    return p
