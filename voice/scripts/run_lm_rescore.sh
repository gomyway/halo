#!/bin/bash
# T8661 sprint r7 a1, steer 14:45Z step 2(a): base Qwen3-4B as a plain LM over each hypothesis text (SUM of
# token log-probs), score = ctc + w_lm*lm_sum + w_kenlm*lm, weights chosen on dev only. 8-lists and wide-32 lists.
# Waits for the wide-32 run to end (the two never share the GPU). Full logs under runs/rescorer-sft/lmrescore/.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/rescorer-sft; L=$R/lmrescore; mkdir -p $W/$L; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
for i in $(seq 1 160); do pgrep -f "rescore_eval.py --ckpt /work/runs/rescorer-sft/qwen3-4b-lora16-r7/checkpoint-332" >/dev/null || break; sleep 15; done
run() { # name lists-dir suffix
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore $1 ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore.py \
    --lists dev_clean dev_other ${2:+--lists-dir $2} ${3:+--suffix $3} --dump \
    --w-lm 0 0.1 0.2 0.3 0.5 0.75 1.0 --w-kenlm 0 0.005 0.01 0.02 0.05 0.1 --w-ins 0 0.05 0.1 \
    --out /work/$L/$1.json > $W/$L/$1.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $W/$L/$1.full.log | tail -5
  [ -f $W/$L/$1.json ] || echo "FAILED $1 (see $L/$1.full.log)"
}
run base-8 "" ""
run base-wide32 /work/runs/ears_nbest_wide32 nbest32d
echo "=== [$(date -u +%H:%M:%S)] LM-RESCORE DONE ==="
