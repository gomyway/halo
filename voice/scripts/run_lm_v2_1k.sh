#!/bin/bash
# T8661 steer 19:40Z step 2: v2 domain LM continued to 1000 steps (same corpus form, packed data, recipe),
# then checkpoints 250/500/750/1000 scored on dev ONLY, directly on the WIDE 32-hypothesis lists.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/lm-sft; N=qwen3-4b-librispeech-v2-1k-r7; M=$R/$N.meta; mkdir -p $M; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
cp configs/lm-qwen3-4b-librispeech-v2-1k.yaml $M/config.yaml
sha256sum configs/lm-qwen3-4b-librispeech-v2-1k.yaml > $M/input_sha256.txt
cat data/librispeech-lm/slices_v2/all/stats.json >> $M/input_sha256.txt
git -C halo-voice rev-parse HEAD > $M/halo_commit.txt
VIRTUAL_ENV=$W/.venv-wh uv pip freeze > $M/pip-freeze-host-whitehalo.txt
date -u +%FT%TZ > $M/started_at.txt
$W/.venv-wh/bin/whitehalo launch sft configs/lm-qwen3-4b-librispeech-v2-1k.yaml --repo $W/halo-voice --mount $W:/work \
  --env HF_HOME=/work/data/hf --env HF_HUB_OFFLINE=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env TOKENIZERS_PARALLELISM=false --env-file none --scratch none --format text > $M/train.log 2>&1
echo "rc=$?" > $M/exit_code.txt; date -u +%FT%TZ > $M/finished_at.txt; cat $M/exit_code.txt
E=$R/eval_v2; mkdir -p $E
for c in 500 750 1000 250; do
  ck=/work/$R/$N/checkpoint-$c
  [ -f $R/$N/checkpoint-$c/adapter_model.safetensors ] || { echo "no checkpoint $c"; continue; }
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore v2-1k ckpt-$c wide32 ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore.py --ckpt $ck \
    --lists dev_clean dev_other --lists-dir /work/runs/ears_nbest_wide32 --suffix nbest32d --dump \
    --w-lm 0 0.2 0.5 0.75 1.0 1.5 --w-kenlm 0 0.02 0.05 0.1 --w-ins 0 \
    --out /work/$E/lm2-1k-ckpt-$c-wide32.json > $E/lm2-1k-ckpt-$c-wide32.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $E/lm2-1k-ckpt-$c-wide32.full.log | tail -4
done
echo "=== [$(date -u +%H:%M:%S)] LM V2-1K DONE ==="
