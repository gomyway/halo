#!/bin/bash
# T8661: the ONE held-out run (owner steer 19:40Z item 3), on the model and weights selected on dev only:
#   8B domain LM, checkpoint 250 (runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-250)
#   score = ctc + w_lm * lm_sum + w_kenlm * lm  with the dev-mean pair (w_lm, w_kenlm) from
#   runs/lm-sft/eval_v2/lm2-8b-ckpt-250-wide64.json (fixed here, before any test score is seen).
# Sets: test-clean (2620), test-other (2939), real-world clean and augmented (600 + 600), 64-distinct lists.
# No selection happens on this run. Full log runs/lm-sft/heldout/heldout.full.log.
set -uo pipefail
W=/data/workstreams/T8661/work; H=runs/lm-sft/heldout; mkdir -p $H; cd $W
for i in $(seq 1 80); do grep -q "WIDE64 HELD-OUT DECODE DONE" logs/ears_wide64_test.log 2>/dev/null && break; sleep 15; done
grep -q "WIDE64 HELD-OUT DECODE DONE" logs/ears_wide64_test.log || { echo "held-out lists not ready"; exit 1; }
# Fixed on dev BEFORE any held-out score exists (dev mean over the 64-wide dev lists):
CKPT=${1:-250}; WL=${2:-1.0}; WK=${3:-0.2}; REST="dev_clean 0.0249 dev_other 0.0666 (ckpt-250)"
echo "dev-selected: ckpt-$CKPT w_lm=$WL w_kenlm=$WK ($REST)"
sha256sum runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-$CKPT/adapter_model.safetensors > $H/adapter_sha256.txt
docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore_8b.py \
  --ckpt /work/runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-$CKPT \
  --lists test_clean test_other realworld_clean realworld_aug --lists-dir /work/runs/ears_nbest_wide64 --suffix nbest64d \
  --w-lm $WL --w-kenlm $WK --w-ins 0 --out /work/$H/heldout.json > $H/heldout.full.log 2>&1
echo "rc=$?"; grep -E "^\[|Error|Traceback" $H/heldout.full.log | tail -6
[ -f $H/heldout.json ] && echo "=== [$(date -u +%H:%M:%S)] HELD-OUT DONE ===" || echo "HELD-OUT FAILED"
