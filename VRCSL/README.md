# VRCSL: Contradiction-Aware Choquet–Symbolic Learning for Multimodal Crisis Informatics

Code for **"When Signals Disagree: Contradiction-Aware Choquet–Symbolic Learning for Interpretable Multimodal Crisis Informatics"** (ICASSP 2027 submission).

VRCSL classifies crisis-related social-media posts (text + image). It combines:

- **Choquet neural fusion:** a per-post Sugeno λ-measure over text, image and a VLM-generated rationale. λ is the closed-form root of the normalization condition, so μ(M) = 1 exactly.
- **A parameter-free fuzzy-symbolic stream:** eleven named predicates built from calibrated CLIP concept similarities, including the rationale–evidence disagreement κ and reliability ρ.
- **Predicate-gated coupling:** the symbolic truth values gate and shift the neural representation, and a soft predicate head is trained by distillation.

```
posts ──► VLM rationale + concepts (offline) ──► frozen CLIP ViT-B/32 ──► cached features
                                                                              │
                         ┌────────────────────────────────────────────────────┤
                         ▼                                                    ▼
            Choquet fusion (t, v, r) + concept attention        fuzzy predicates p_sym (κ, ρ)
                         └──────────────► predicate-gated coupling ◄──────────┘
                                                    ▼
                                              classifier
```

## Repository layout

```
vrcsl/
  symbolic.py     calibration (Eq. 1), evidence (Eq. 2), κ/ρ (Eqs. 3–4), 11 predicates (Table 1)
  model.py        projections (Eq. 5), concept attention (Eqs. 6–7), Sugeno measure (Eq. 8),
                  Choquet fusion (Eq. 9), predicate gating (Eqs. 11–13)
  train.py        focal + distillation loss (Eq. 14), mixup, early stopping, all evaluations
  presets.py      every model variant / ablation as a named preset
  data.py         feature cache and test-time corruption utilities
scripts/
  prepare_posts.py        CrisisMMD / generic CSV  →  unified posts.csv
  generate_rationales.py  VLM rationale + concept generation (one process per GPU, resumable)
  encode_clip.py          frozen CLIP features  →  cache/<dataset>.pt
  run_grid.py             parallel (dataset × preset × seed) runs across GPUs
  aggregate.py            mean ± std tables, LaTeX rows, robustness / conflict / κ / per-class CSVs
  analyze_rationales.py   parse stats, attribution accuracy, predicate AUC, annotation sheet
  efficiency.py           head-only and end-to-end (CLIP + VLM) cost
  make_synthetic.py       synthetic cache for smoke tests
prompts/
  rationale_prompt_v2.txt the exact VLM prompt
  PARSING.md              generation settings and deterministic parsing rules
configs/
  label_map_crisismmd.json  original CrisisMMD labels → task classes
run_all.sh                end-to-end pipeline
```


