"""Named model configurations for every experiment in the paper + rebuttal.

Groups
  additive : paper Table 4 (additive ablation)
  split    : rebuttal C4 - separate Choquet fusion from contradiction (rho)
  lambda   : rebuttal 3D0F - Eq. (8) normalisation variants
  mask     : rebuttal 34D3 - predicate masking rate
  gamma    : rebuttal 34D3 - sensitivity to gamma (training-time arg, model = full)
  fusion   : extra - Choquet vs. simple fusions with everything else on

Each preset = (ModelConfig overrides, training-arg overrides).
CHECK: "A0_backbone" must match what the paper's "Baseline (Backbone only)" row
actually was. Here it is concat fusion of projected text+image, no rationale.
"""

FULL = dict(use_rationale=True, use_concept_attn=True, fusion="choquet",
            lambda_mode="closed_form", use_symbolic=True, use_soft_head=True,
            use_rho=True, pred_mask_rate=0.10)


def _p(**kw):
    d = dict(FULL)
    d.update(kw)
    return d


PRESETS = {
    # ---- Table 4, additive ------------------------------------------------
    "A0_backbone":   (_p(use_rationale=False, use_concept_attn=False, fusion="concat",
                         use_symbolic=False, use_soft_head=False), {}),
    "A1_rationale":  (_p(use_concept_attn=False, fusion="concat", use_symbolic=False,
                         use_soft_head=False), {}),      # = 34D3's "rationale as extra view" baseline
    "A2_concept":    (_p(fusion="concat", use_symbolic=False, use_soft_head=False), {}),
    "A3_symbolic":   (_p(fusion="concat", use_soft_head=False, use_rho=False), {}),
    "A4_softhead":   (_p(fusion="concat", use_rho=False), {}),
    "A5_full":       (_p(), {}),
    # ---- C4 split: Choquet vs. contradiction --------------------------------
    "S1_choquet_no_rho": (_p(use_rho=False), {}),
    "S2_rho_meanfusion": (_p(fusion="mean"), {}),
    "S3_rho_concat":     (_p(fusion="concat"), {}),
    # ---- Eq. (8) lambda --------------------------------------------------
    "L_free":        (_p(lambda_mode="free"), {}),        # paper's Eq. 8 as written
    "L_normalized":  (_p(lambda_mode="normalized"), {}),  # divide by mu(M)
    "L_closed":      (_p(lambda_mode="closed_form"), {}),
    # ---- predicate masking --------------------------------------------------
    "M00": (_p(pred_mask_rate=0.0), {}),
    "M05": (_p(pred_mask_rate=0.05), {}),
    "M10": (_p(pred_mask_rate=0.10), {}),
    "M20": (_p(pred_mask_rate=0.20), {}),
    "M30": (_p(pred_mask_rate=0.30), {}),
    # ---- gamma sensitivity --------------------------------------------------
    "G1":  (_p(), {"gamma": 1.0}),
    "G2":  (_p(), {"gamma": 2.0}),
    "G4":  (_p(), {"gamma": 4.0}),
    "G8":  (_p(), {"gamma": 8.0}),
    "G16": (_p(), {"gamma": 16.0}),
    # ---- other fusions with everything else on --------------------------------
    "F_max":  (_p(fusion="max"), {}),
}

GROUPS = {
    "additive": ["A0_backbone", "A1_rationale", "A2_concept", "A3_symbolic", "A4_softhead", "A5_full"],
    "split":    ["S1_choquet_no_rho", "S2_rho_meanfusion", "S3_rho_concat", "A5_full"],
    "lambda":   ["L_free", "L_normalized", "L_closed"],
    "mask":     ["M00", "M05", "M10", "M20", "M30"],
    "gamma":    ["G1", "G2", "G4", "G8", "G16"],
    "fusion":   ["F_max", "S2_rho_meanfusion", "S3_rho_concat", "A5_full"],
}
GROUPS["rebuttal"] = sorted(set(GROUPS["additive"] + GROUPS["split"] + GROUPS["lambda"] + GROUPS["mask"]))
GROUPS["all"] = sorted(PRESETS)
