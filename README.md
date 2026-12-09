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

## Installation

```bash
python -m venv vrcsl_env && source vrcsl_env/bin/activate
pip install -r requirements.txt
```

The VLM (`meta-llama/Llama-3.2-11B-Vision-Instruct`) is gated on Hugging Face. Request access, then run `huggingface-cli login`.

Smoke test, with no data or GPU needed:

```bash
python scripts/make_synthetic.py --out cache/synthetic.pt
python scripts/run_grid.py --groups split --seeds 0 1 --datasets synth=cache/synthetic.pt \
    --gpus 0 --extra "--device cpu --epochs 10"
python scripts/aggregate.py
```

## Data

**CrisisMMD v2.0.** Download it from the [CrisisMMD page](https://www.kaggle.com/datasets/seaninggg/crisismmd-multimodal-crisis-dataset). You need the humanitarian-task TSVs (`task_humanitarian_text_img_{train,dev,test}.tsv`) and the `data_image/` folder. First inspect the TSVs: this shows the columns, label counts, and whether they are the agreed-label or the full version.

```bash
python scripts/prepare_posts.py inspect --tsv_dir /path/to/tsvs --image_root /path/to/data_image
```

Then build the posts file. The agreed-label setting keeps posts whose text and image labels agree; disagreeing test posts are kept as a separate `conflict_test` split.

```bash
python scripts/prepare_posts.py crisismmd --tsv_dir /path/to/tsvs --image_root /path/to/data_image \
    --label_map configs/label_map_crisismmd.json --agreed_only --out data/crisismmd/posts_agreed.csv
```

| Class (CrisisMMD) | Original labels | Train | Val | Test |
|---|---|---|---|---|
| Affected individuals | affected, injured or dead, missing or found | 71 | 9 | 9 |
| Infrastructure and utility damage | infrastructure and utility damage, vehicle damage | 612 | 80 | 81 |
| Rescue, volunteering or donation | rescue, volunteering or donation effort | 912 | 149 | 126 |
| Not humanitarian | not humanitarian | 3,252 | 521 | 504 |
| *Total* | *("other relevant information" removed)* | 4,847 | 759 | 720 |

**TSEqD.** Use any CSV with the columns `id, text, image, label, split`:

```bash
python scripts/prepare_posts.py generic --csv /path/to/tseqd.csv --id_col id --text_col text \
    --image_col image --image_root /path/to/images --label_col label --split_col split \
    --out data/tseqd/posts.csv
```

| Class (TSEqD) | Train | Val | Test |
|---|---|---|---|
| Rescue and donation | 1,370 | 172 | 171 |
| Not relevant / cannot judge | 1,357 | 170 | 169 |
| Injured or dead people | 580 | 73 | 72 |
| Other relevant information | 390 | 48 | 49 |
| Affected individuals | 228 | 28 | 29 |
| *Total* | 3,925 | 491 | 490 |

## Pipeline

### 1. Generate VLM rationales and concepts

The prompt is in [`prompts/rationale_prompt_v2.txt`](prompts/rationale_prompt_v2.txt), and the parsing rules are in [`prompts/PARSING.md`](prompts/PARSING.md). Run one process per GPU; each shard writes its own JSONL file and resumes if interrupted.

```bash
N=8
for g in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$g nohup python scripts/generate_rationales.py \
    --posts data/crisismmd/posts_agreed.csv --out data/crisismmd/rationales_v2 \
    --dtype bfloat16 --shard $g --num_shards $N > logs/gen_$g.log 2>&1 &
done
```

Speed is about 1.3 s per post on one A100 (40 GB), with roughly 25 GB of memory per process. Use `--dtype float16` on V100 GPUs.

### 2. Encode with frozen CLIP

```bash
python scripts/encode_clip.py --posts data/crisismmd/posts_agreed.csv \
    --rationales data/crisismmd/rationales_v2 --out cache/crisismmd.pt
```

### 3. Train and evaluate

A single run takes seconds to minutes on cached features:

```bash
python -m vrcsl.train --features cache/crisismmd.pt --dataset crisismmd --preset A5_full --seed 0
```

All experiments run in parallel; finished runs are skipped on relaunch:

```bash
python scripts/run_grid.py --groups rebuttal gamma fusion --seeds 0 1 2 3 4 \
    --datasets crisismmd=cache/crisismmd.pt --gpus 0-7 --jobs_per_gpu 6 --out results
python scripts/aggregate.py --results results --out_dir tables
```

Or run everything with `bash run_all.sh all`, after setting the paths at its top or as environment variables.

### 4. Analyses

```bash
python scripts/analyze_rationales.py --features cache/crisismmd.pt \
    --rationales data/crisismmd/rationales_v2 --posts data/crisismmd/posts_agreed.csv
python scripts/efficiency.py --rationales data/crisismmd/rationales_v2
```

## Presets

| Group | Presets | Purpose |
|---|---|---|
| `additive` | `A0_backbone`, `A1_rationale`, `A2_concept`, `A3_symbolic`, `A4_softhead`, `A5_full` | additive ablation; `A1` is the rationale-as-extra-view baseline |
| `split` | `S1_choquet_no_rho`, `S2_rho_meanfusion`, `S3_rho_concat`, `A5_full` | separates Choquet fusion from contradiction modelling |
| `lambda` | `L_free`, `L_normalized`, `L_closed` | Sugeno λ: free, divided by μ(M), closed-form root |
| `mask` | `M00` … `M30` | predicate masking rate |
| `gamma` | `G1` … `G16` | comparison sharpness γ |
| `fusion` | `F_max`, `S2_rho_meanfusion`, `S3_rho_concat`, `A5_full` | fusion operators with everything else on |

Every run writes `results/<dataset>/<preset>/seed<k>.json`, which contains:

- test Acc, macro-F1 and weighted-F1, plus per-class F1 and the confusion matrix;
- results on conflicting posts, scored against the dataset, text and image labels;
- κ-binned accuracy and mean ρ;
- robustness under corruption of τ, the rationale, the concepts, or all three at 10/30/50/100%;
- predicate-head fidelity and μ(M) statistics.

## Default hyperparameters

| | |
|---|---|
| CLIP | ViT-B/32 (frozen), d = 512 |
| Hidden size H / heads / dropout | 256 / 4 / 0.5 |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-3, batch 64 |
| Loss | focal (γ_f = 2) + β·BCE distillation, β = 0.5 |
| Mixup | Beta(0.2, 0.2) on CLIP features |
| Symbolic γ | 4 |
| Predicate masking | 10% of samples |
| Early stopping | validation macro-F1, patience 10 (max 100 epochs) |


Efficiency per post:

| Component | Cost |
|---|---|
| Trainable head | 0.0038 GFLOPs |
| Frozen CLIP (image + 6 text strings) | 43.6 GFLOPs |
| VLM generation | 1.3 s (A100, offline, once per post) |

