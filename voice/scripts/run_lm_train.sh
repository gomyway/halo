#!/bin/bash
# T8661 sprint r7 a1, steer 14:45Z step 2(b): pack a decontaminated LibriSpeech LM sample, continued-pretrain
# Qwen3-4B (LoRA) in Halo, then score the checkpoints on dev ONLY in the shipped form.
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/lm-sft; M=$R/qwen3-4b-librispeech-r7.meta; mkdir -p $M; cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1
for i in $(seq 1 80); do grep -q "written" logs/sample_lm.log 2>/dev/null && break; sleep 15; done
grep -q "written" logs/sample_lm.log || { echo "sample not ready"; exit 1; }
cat logs/sample_lm.log
sha256sum data/librispeech-lm/train/lm_train_8m.txt > $M/input_sha256.txt
cat data/librispeech-lm/slices/all/stats.json >> $M/input_sha256.txt
# 1. pack (skipped when the packed dataset already exists)
if [ ! -d data/librispeech-lm/train/packed_8m ]; then
echo "=== [$(date -u +%H:%M:%S)] pack ==="
docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
  halo:blackwell-1.3.0 /workspace/scripts/before_training/prepare_dataset.py \
  --input /work/data/librispeech-lm/train/jsonl_8m/lm_train_8m.jsonl --output /work/data/librispeech-lm/train/packed_8m \
  --model_name_or_path /work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --mode text --text_field text --max_length 1024 --test_size 0.0 --pack_sequences --packing_strategy bfd \
  --overwrite > $M/pack.log 2>&1
echo "pack rc=$?"
[ -d data/librispeech-lm/train/packed_8m ] || { echo "PACK FAILED"; exit 1; }
fi
# 2. train
cp configs/lm-qwen3-4b-librispeech.yaml $M/config.yaml
git -C halo-voice rev-parse HEAD > $M/halo_commit.txt
VIRTUAL_ENV=$W/.venv-wh uv pip freeze > $M/pip-freeze-host-whitehalo.txt
$W/.venv-wh/bin/whitehalo version > $M/whitehalo-version.txt 2>&1
date -u +%FT%TZ > $M/started_at.txt
$W/.venv-wh/bin/whitehalo launch sft configs/lm-qwen3-4b-librispeech.yaml --repo $W/halo-voice --mount $W:/work \
  --env HF_HOME=/work/data/hf --env HF_HUB_OFFLINE=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env TOKENIZERS_PARALLELISM=false --env-file none --scratch none --format text > $M/train.log 2>&1
echo "rc=$?" > $M/exit_code.txt; date -u +%FT%TZ > $M/finished_at.txt
cat $M/exit_code.txt
# 3. dev-only scoring in the shipped form (guard first on the last checkpoint)
E=$R/eval; mkdir -p $E
dock() { docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 "$@"; }
for c in 250 500 750 1000; do
  ck=/work/$R/qwen3-4b-librispeech-r7/checkpoint-$c
  [ -f $R/qwen3-4b-librispeech-r7/checkpoint-$c/adapter_model.safetensors ] || { echo "no checkpoint $c"; continue; }
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore dev ckpt-$c ==="
  dock /work/scripts/lm_rescore.py --ckpt $ck --lists dev_clean dev_other --dump \
    --w-lm 0 0.1 0.2 0.3 0.5 0.75 1.0 --w-kenlm 0 0.005 0.01 0.02 0.05 0.1 --w-ins 0 \
    --out /work/$E/lm-ckpt-$c-8.json > $E/lm-ckpt-$c-8.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $E/lm-ckpt-$c-8.full.log | tail -4
done
echo "=== [$(date -u +%H:%M:%S)] LM TRAIN+DEV DONE ==="
