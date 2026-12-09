#!/bin/bash
# T8661 lane C on HF Jobs (halo 1.3.0, public.ecr.aws/whitecircle/halo:blackwell, rtx-pro-6000).
# MODE=smoke|full : halo launch sft $CFG, then greedy dev inference of base (if INFER_BASE=1) and each checkpoint.
# MODE=frozen     : no training; download the named adapters and run the frozen held-out suites ONCE.
# env: MODE CFG TAG CKPTS INFER_BASE SUITES ("name=relpath ...") FROZEN_CANDS / PRIOR_CANDS ("name=repo_subdir ...")
set -euo pipefail
MODE=${MODE:-full}; TAG=${TAG:-x}; INFER_BASE=${INFER_BASE:-1}
MODEL=Qwen/Qwen3-8B; REV=b968826d9c46dd6066d109eabc6255188de91218
REPO=gomyway/t8661-lane-c-brain
L=/work/logs; mkdir -p $L /work/adapters /work/evals
ts() { date -u +%FT%TZ; }
log() { echo "[$(ts)] $*"; }
export HF_HOME=/work/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
P=""; LIMIT=""
if [ "$MODE" = smoke ]; then P="smoke/"; LIMIT="--limit 8"; fi
upload_logs() { hf upload $REPO $L ${P}logs/$TAG --repo-type model --commit-message "lane-C $TAG $MODE logs" >/dev/null 2>&1 || true; }
nvidia-smi --query-gpu=memory.used --format=csv -l 5 > $L/gpumem.csv 2>/dev/null & MP=$!
trap 'rc=$?; log "exit rc=$rc"; kill $MP 2>/dev/null || true; upload_logs' EXIT

log "lane-C $TAG start mode=$MODE cfg=${CFG:-none} ckpts=${CKPTS:-none}"
pip list 2>/dev/null | grep -i -E "^(halo|whitehalo|torch|transformers|peft|trl) " | tee $L/versions.txt
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $L/versions.txt
log "download $MODEL@$REV"
hf download $MODEL --revision $REV >/dev/null
CANDS=()
[ "$INFER_BASE" = 1 ] && CANDS+=(--cand base)
if [ "$MODE" != frozen ]; then
  OUT=$(grep -E '^output_dir:' /work/configs/$CFG | awk '{print $2}')
  OVR=""; [ "$MODE" = smoke ] && OVR="--max_steps=2 --save_steps=2"
  sha256sum /work/configs/$CFG /work/data/*.jsonl | tee $L/inputs_sha256.txt
  log "halo launch sft $CFG $OVR"
  halo launch sft /work/configs/$CFG $OVR 2>&1 | tee $L/train.log
  grep -E "train_runtime|'loss'" $L/train.log | tail -4 || true
  ls $OUT
  for c in $CKPTS; do
    cp -r $OUT/checkpoint-$c /work/adapters/checkpoint-$c; rm -f /work/adapters/checkpoint-$c/{optimizer.pt,scheduler.pt,rng_state.pth}
    CANDS+=(--cand $TAG-s$c=/work/adapters/checkpoint-$c)
  done
  log "upload adapters"
  hf upload $REPO /work/adapters ${P}adapters/$TAG --repo-type model --commit-message "lane-C $TAG $MODE LoRA adapters" >/dev/null
fi
if [ -n "${FROZEN_CANDS:-}${PRIOR_CANDS:-}" ]; then
  for nc in ${FROZEN_CANDS:-} ${PRIOR_CANDS:-}; do
    n=${nc%%=*}; sub=${nc#*=}
    hf download $REPO --include "$sub/*" --local-dir /work/dl >/dev/null
    CANDS+=(--cand $n=/work/dl/$sub)
  done
fi
SARGS=(); for s in $SUITES; do SARGS+=(--suite ${s%%=*}=/work/${s#*=}); done
log "inference ${CANDS[*]} on $SUITES"
python /work/scripts/job_infer.py --model $MODEL --rev $REV --sys /work/data/sys.txt --out /work/evals \
  "${SARGS[@]}" "${CANDS[@]}" $LIMIT 2>&1 | grep -v -E "Warning|warn" | tee $L/infer.log
awk -F, 'NR>1{gsub(/ MiB/,"",$1); if($1>m)m=$1} END{print "peak GPU MiB", m}' $L/gpumem.csv | tee -a $L/versions.txt
log "upload evals"
hf upload $REPO /work/evals ${P}evals/$TAG --repo-type model --commit-message "lane-C $TAG $MODE eval outputs" >/dev/null
log "DONE $TAG mode=$MODE"
