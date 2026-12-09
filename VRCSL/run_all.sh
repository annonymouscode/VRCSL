#!/usr/bin/env bash
# End-to-end pipeline on a multi-GPU server. Run steps one at a time the first time:
#   bash run_dgx.sh prep | generate | encode | train | analyze | all
# Edit the paths below first.
set -euo pipefail

CRISISMMD_TSV=${CRISISMMD_TSV:-/path/to/CrisisMMD_v2.0/crisismmd_datasplit_all}  # task_humanitarian_text_img_{train,dev,test}.tsv
CRISISMMD_IMG=${CRISISMMD_IMG:-/path/to/CrisisMMD_v2.0/data_image}  # california_wildfires/, hurricane_harvey/, ...
TSEQD_CSV=${TSEQD_CSV:-/path/to/TSEqD/tseqd.csv}              # columns: id,text,image,label,split
TSEQD_IMG=${TSEQD_IMG:-/path/to/TSEqD/images}
GPUS=${GPUS:-"0-7"}
NGPU=${NGPU:-8}
JOBS_PER_GPU=4       # head training is tiny; 4-8 runs per GPU is fine
SEEDS="0 1 2 3 4"
VLM=meta-llama/Llama-3.2-11B-Vision-Instruct
DTYPE=${DTYPE:-bfloat16}   # A100/H100: bfloat16; V100: float16

step=${1:-all}
mkdir -p data cache results tables logs

if [[ $step == prep || $step == all ]]; then
  python scripts/prepare_posts.py inspect --tsv_dir $CRISISMMD_TSV --image_root $CRISISMMD_IMG
  python scripts/prepare_posts.py crisismmd --tsv_dir $CRISISMMD_TSV --image_root $CRISISMMD_IMG \
      --label_map configs/label_map_crisismmd.json --agreed_only --out data/crisismmd/posts_agreed.csv
  python scripts/prepare_posts.py generic --csv $TSEQD_CSV --id_col id --text_col text \
      --image_col image --image_root $TSEQD_IMG --label_col label --split_col split \
      --out data/tseqd/posts.csv
fi

if [[ $step == generate || $step == all ]]; then
  # one VLM process per GPU; skip this step if you already have the paper's rationales
  for ds in crisismmd tseqd; do
    for g in $(seq 0 $((NGPU-1))); do
      CUDA_VISIBLE_DEVICES=$g python scripts/generate_rationales.py \
          --posts data/$ds/posts.csv --out data/$ds/rationales_v2 --model $VLM --dtype $DTYPE \
          --shard $g --num_shards $NGPU > logs/gen_${ds}_$g.log 2>&1 &
    done
    wait
  done
fi

if [[ $step == encode || $step == all ]]; then
  CUDA_VISIBLE_DEVICES=0 python scripts/encode_clip.py --posts data/crisismmd/posts_agreed.csv \
      --rationales data/crisismmd/rationales_v2 --out cache/crisismmd.pt &
  CUDA_VISIBLE_DEVICES=1 python scripts/encode_clip.py --posts data/tseqd/posts.csv \
      --rationales data/tseqd/rationales_v2 --out cache/tseqd.pt &
  wait
fi

if [[ $step == train || $step == all ]]; then
  python scripts/run_grid.py --groups rebuttal gamma fusion --seeds $SEEDS \
      --datasets crisismmd=cache/crisismmd.pt tseqd=cache/tseqd.pt \
      --gpus $GPUS --jobs_per_gpu $JOBS_PER_GPU --out results --logs logs
  python scripts/aggregate.py --results results --out_dir tables
fi

if [[ $step == analyze || $step == all ]]; then
  for ds in crisismmd tseqd; do
    python scripts/analyze_rationales.py --features cache/$ds.pt --rationales data/$ds/rationales_v2 \
        --posts data/$ds/posts.csv --out tables/rationale_quality_$ds.json
    python scripts/efficiency.py --features cache/$ds.pt --rationales data/$ds/rationales_v2 \
        --presets A0_backbone A1_rationale A5_full --out tables/efficiency_$ds.json
  done
fi
