#!/bin/bash
# T8661 steer 17:12Z: UNTRAINED bigger brains in the shipped form, dev only (which size can reach about 0.024 on
# dev-clean before any Halo training run is spent on it). Waits for the v2 domain-LM job to finish.
#   Qwen3-8B bf16 (16 GB) on the 8-lists and the wide-32 lists; Qwen3-14B in 4-bit (nf4) on the 8-lists.
set -uo pipefail
W=/data/workstreams/T8661/work; L=runs/lm-sft/big; mkdir -p $L; cd $W
for i in $(seq 1 240); do grep -q "LM V2 TRAIN+DEV DONE" logs/lm_train_v2.log 2>/dev/null && break; sleep 15; done
dock() { docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 "$@"; }
W8="--w-lm 0 0.1 0.2 0.3 0.5 0.75 1.0 --w-kenlm 0 0.005 0.01 0.02 0.05 0.1 --w-ins 0"
run() { # name script extra-args...
  n=$1; s=$2; shift 2
  echo "=== [$(date -u +%H:%M:%S)] $n ==="
  dock /work/scripts/$s --lists dev_clean dev_other --dump $W8 "$@" --out /work/$L/$n.json > $L/$n.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $L/$n.full.log | tail -4
  [ -f $L/$n.json ] || echo "FAILED $n"
}
run base8b-8 lm_rescore_8b.py --ckpt base
run base8b-wide32 lm_rescore_8b.py --ckpt base --lists-dir /work/runs/ears_nbest_wide32 --suffix nbest32d
run base14b4bit-8 lm_rescore_14b.py --ckpt base
echo "=== [$(date -u +%H:%M:%S)] BIG UNTRAINED DONE ==="
