#!/bin/bash
# T8661 sprint r7 a1: score-fusion sweep on dev-clean + dev-other ONLY (steer lever a). No test list is read.
# The complete, unfiltered container log is written under runs/rescorer-sft/fusion/<name>.full.log.
# Usage: scripts/run_fusion.sh [checkpoint numbers | base ...]   (default: 332 base)
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/rescorer-sft; F=$R/fusion; mkdir -p $W/$F; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
A="0 0.02 0.05 0.1 0.2 0.4 1"; B="0 0.002 0.005 0.01 0.02 0.05 0.1"
for a in ${@:-332 base}; do
  ck=/work/$R/qwen3-4b-lora16-r7/checkpoint-$a; name=fus-ckpt-$a
  [ "$a" = base ] && ck=base && name=fus-base
  [ -f $W/$F/$name.json ] && { echo "have $name"; continue; }
  echo "=== [$(date -u +%H:%M:%S)] fusion $name -> $F/$name.full.log ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/fusion_eval.py \
    --ckpt $ck --lists dev_clean dev_other --dump --grid-a $A --grid-b $B --out /work/$F/$name.json \
    > $W/$F/$name.full.log 2>&1
  rc=$?
  grep -E -e "^\[|Error|error:|Traceback" $W/$F/$name.full.log | tail -6
  echo "rc=$rc"
  [ -f $W/$F/$name.json ] || echo "FAILED $name (see $F/$name.full.log)"
done
echo "=== [$(date -u +%H:%M:%S)] FUSION DONE ==="
