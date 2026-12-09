#!/bin/bash
# T8661: the domain LM (v2, hypothesis-form corpus) on the WIDE 32-hypothesis dev lists. Dev only; no training.
# Needs no held-out list. Full logs under runs/lm-sft/eval_v2/.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/lm-sft; E=$R/eval_v2; mkdir -p $E; cd $W
for c in 250 125; do
  ck=/work/$R/qwen3-4b-librispeech-v2-r7/checkpoint-$c
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore v2 ckpt-$c wide32 ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore.py --ckpt $ck \
    --lists dev_clean dev_other --lists-dir /work/runs/ears_nbest_wide32 --suffix nbest32d --dump \
    --w-lm 0 0.1 0.2 0.3 0.5 0.75 1.0 1.5 --w-kenlm 0 0.005 0.01 0.02 0.05 0.1 0.2 --w-ins 0 \
    --out /work/$E/lm2-ckpt-$c-wide32.json > $E/lm2-ckpt-$c-wide32.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $E/lm2-ckpt-$c-wide32.full.log | tail -4
done
echo "=== [$(date -u +%H:%M:%S)] V2 WIDE DONE ==="
