#!/bin/bash
# T8661 sprint r7 a1: dev-only selection for the rescorer. Scores the untrained base and every saved checkpoint
# with scripts/rescore_eval.py on the frozen dev-clean and dev-other ears lists (inside the Halo image, GPU).
# Selection = lowest mean of dev-clean and dev-other WER. Test lists are never read here.
# Usage: scripts/run_rescore_select.sh [checkpoint numbers...]   (default: base 83 166 249 332 415)
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/rescorer-sft; E=$W/$R/eval; mkdir -p $E; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
RUN=$R/qwen3-4b-lora16-r7
score() { # container ckpt path (or base)  name
  name=$2
  [ -f $E/$name.json ] && { echo "have $name"; return 0; }
  echo "=== [$(date -u +%H:%M:%S)] eval $name ($1) ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/rescore_eval.py \
    --ckpt "$1" --lists dev_clean dev_other --out /work/$R/eval/$name.json 2>&1 \
    | grep --line-buffered -E -e "^\[|Error|error:|Traceback|out of memory"
  [ -f $E/$name.json ] || echo "FAILED $name"
}
for a in ${@:-base 83 166 249 332 415}; do
  [ "$a" = base ] && score base base || score /work/$RUN/checkpoint-$a ckpt-$a
done
echo "=== [$(date -u +%H:%M:%S)] SELECT DONE: $(ls $E/*.json 2>/dev/null | grep -v -E 'rows|test' | wc -l) score files ==="
