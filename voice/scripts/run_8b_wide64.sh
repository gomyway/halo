#!/bin/bash
# T8661: the 8B domain LM (v2 recipe, ckpt-250) on the 64-distinct dev lists. Dev only, no training.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/lm-sft; E=$R/eval_v2; cd $W
for c in 250 125; do
  ck=/work/$R/qwen3-8b-librispeech-v2-r7/checkpoint-$c
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore 8b ckpt-$c wide64 ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore_8b.py --ckpt $ck \
    --lists dev_clean dev_other --lists-dir /work/runs/ears_nbest_wide64 --suffix nbest64d --dump \
    --w-lm 0 0.5 0.75 1 1.5 --w-kenlm 0 0.05 0.1 0.2 --w-ins 0 \
    --out /work/$E/lm2-8b-ckpt-$c-wide64.json > $E/lm2-8b-ckpt-$c-wide64.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $E/lm2-8b-ckpt-$c-wide64.full.log | tail -4
done
echo "=== [$(date -u +%H:%M:%S)] 8B WIDE64 DONE ==="
