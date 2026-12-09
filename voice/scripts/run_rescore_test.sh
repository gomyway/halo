#!/bin/bash
# T8661 sprint r7 a1: held-out report for ONE checkpoint already selected on dev (dev-clean + dev-other only).
# Usage: scripts/run_rescore_test.sh <checkpoint number> <name>
# Scores test-clean (2620), test-other (2939) and the frozen real-world slices (600 + 600) with the VoiceEdge
# matched normalizer, and the adapter's sha256. Run once per selected model.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/rescorer-sft; E=$W/$R/eval; mkdir -p $E; cd $W
CK=$R/qwen3-4b-lora16-r7/checkpoint-$1; NAME=$2
[ -f "$CK/adapter_model.safetensors" ] || { echo "no adapter at $CK"; exit 1; }
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/rescore_eval.py \
  --ckpt /work/$CK --lists test_clean test_other realworld_clean realworld_aug --out /work/$R/eval/$NAME.test.json \
  2>&1 | grep --line-buffered -E -e "^\[|Error|error:|Traceback|out of memory"
sha256sum $CK/adapter_model.safetensors $CK/adapter_config.json > $E/$NAME.adapter_sha256.txt
[ -f $E/$NAME.test.json ] && echo "=== [$(date -u +%H:%M:%S)] TEST DONE $NAME ===" || echo "TEST FAILED $NAME"
