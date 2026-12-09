#!/bin/bash
# T8661 sprint r7 a1 lever b: can the models pick from the 32-distinct dev lists? Dev only.
# 1. the owner's guard (200 random dev-clean rows) on base and ckpt-332 with the WIDE lists; any failure stops here.
# 2. full dev-clean + dev-other scoring on the wide lists for ckpt-332 and base.
# Complete logs under runs/rescorer-sft/eval/wide/ .
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/rescorer-sft; E=$R/eval/wide; mkdir -p $W/$E; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
D=/work/runs/ears_nbest_wide32; S=nbest32d
dock() { # script out-json args...
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 "$@"
}
for a in base 332; do
  ck=base; [ "$a" = 332 ] && ck=/work/$R/qwen3-4b-lora16-r7/checkpoint-332
  echo "=== [$(date -u +%H:%M:%S)] guard wide $a ==="
  dock /work/scripts/rescore_guard.py --ckpt $ck --lists-dir $D --suffix $S > $W/$E/guard-$a.full.log 2>&1
  rc=$?; grep -E "^GUARD" $W/$E/guard-$a.full.log | cut -c1-900
  echo "guard rc=$rc"; [ $rc -ne 0 ] && { echo "GUARD FAILED for $a: full pass not started"; exit 1; }
done
for a in 332 base; do
  ck=base; [ "$a" = 332 ] && ck=/work/$R/qwen3-4b-lora16-r7/checkpoint-332
  echo "=== [$(date -u +%H:%M:%S)] wide dev eval $a ==="
  dock /work/scripts/rescore_eval.py --ckpt $ck --lists dev_clean dev_other --lists-dir $D --suffix $S \
    --out /work/$E/wide-$a.json > $W/$E/wide-$a.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $W/$E/wide-$a.full.log | tail -4
  [ -f $W/$E/wide-$a.json ] || echo "FAILED wide-$a"
done
echo "=== [$(date -u +%H:%M:%S)] WIDE DEV EVAL DONE ==="
