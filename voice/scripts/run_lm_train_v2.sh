#!/bin/bash
# T8661 steer 17:12Z: domain LM v2 (hypothesis text form). Waits for the v2 corpus, samples 8M lines uniformly,
# packs, trains 250 steps, then scores checkpoints on dev ONLY in the shipped form (8-lists).
set -uo pipefail
W=/data/workstreams/T8661/work; R=runs/lm-sft; M=$R/qwen3-4b-librispeech-v2-r7.meta; mkdir -p $M; cd $W
export HF_HUB_OFFLINE=1
for i in $(seq 1 80); do [ -f data/librispeech-lm/slices_v2/all/stats.json ] && grep -q shards logs/make_lm_corpus_v2.log && break; sleep 15; done
[ -f data/librispeech-lm/slices_v2/all/stats.json ] || { echo "v2 corpus not ready"; exit 1; }
cat logs/make_lm_corpus_v2.log
mkdir -p data/librispeech-lm/train/jsonl_v2
.venv-voice/bin/python scripts/sample_lm_corpus.py data/librispeech-lm/slices_v2/all data/librispeech-lm/train/lm_v2_8m.txt 8000000 8661 > $M/sample.log 2>&1
.venv-voice/bin/python -c "
import json
with open('data/librispeech-lm/train/lm_v2_8m.txt') as f, open('data/librispeech-lm/train/jsonl_v2/lm_v2_8m.jsonl','w') as o:
    [o.write(json.dumps({'text': l.rstrip(chr(10))})+chr(10)) for l in f]
"
echo "=== [$(date -u +%H:%M:%S)] pack v2 ==="
docker run --rm --entrypoint python -e HF_HUB_OFFLINE=1 -v $W:/work halo:blackwell-1.3.0 /workspace/scripts/before_training/prepare_dataset.py \
  --input /work/data/librispeech-lm/train/jsonl_v2/lm_v2_8m.jsonl --output /work/data/librispeech-lm/train/packed_v2 \
  --model_name_or_path /work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --mode text --text_field text --max_length 1024 --test_size 0.0 --pack_sequences --packing_strategy bfd --overwrite > $M/pack.log 2>&1
echo "pack rc=$?"; [ -d data/librispeech-lm/train/packed_v2 ] || { echo "PACK FAILED"; tail -3 $M/pack.log; exit 1; }
cp configs/lm-qwen3-4b-librispeech-v2.yaml $M/config.yaml
sha256sum data/librispeech-lm/train/jsonl_v2/lm_v2_8m.jsonl configs/lm-qwen3-4b-librispeech-v2.yaml > $M/input_sha256.txt
cat data/librispeech-lm/slices_v2/all/stats.json >> $M/input_sha256.txt
git -C halo-voice rev-parse HEAD > $M/halo_commit.txt
date -u +%FT%TZ > $M/started_at.txt
$W/.venv-wh/bin/whitehalo launch sft configs/lm-qwen3-4b-librispeech-v2.yaml --repo $W/halo-voice --mount $W:/work \
  --env HF_HOME=/work/data/hf --env HF_HUB_OFFLINE=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env TOKENIZERS_PARALLELISM=false --env-file none --scratch none --format text > $M/train.log 2>&1
echo "rc=$?" > $M/exit_code.txt; date -u +%FT%TZ > $M/finished_at.txt; cat $M/exit_code.txt
E=$R/eval_v2; mkdir -p $E
for c in 125 250; do
  ck=/work/$R/qwen3-4b-librispeech-v2-r7/checkpoint-$c
  [ -f $R/qwen3-4b-librispeech-v2-r7/checkpoint-$c/adapter_model.safetensors ] || { echo "no checkpoint $c"; continue; }
  echo "=== [$(date -u +%H:%M:%S)] lm-rescore dev v2 ckpt-$c ==="
  docker run --rm --gpus all --entrypoint python -e HF_HOME=/work/data/hf -e HF_HUB_OFFLINE=1 -v $W:/work \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo:blackwell-1.3.0 /work/scripts/lm_rescore.py --ckpt $ck \
    --lists dev_clean dev_other --dump --w-lm 0 0.1 0.2 0.3 0.5 0.75 1.0 --w-kenlm 0 0.005 0.01 0.02 0.05 0.1 --w-ins 0 \
    --out /work/$E/lm2-ckpt-$c-8.json > $E/lm2-ckpt-$c-8.full.log 2>&1
  echo "rc=$?"; grep -E "^\[|Error|Traceback" $E/lm2-ckpt-$c-8.full.log | tail -4
done
echo "=== [$(date -u +%H:%M:%S)] LM V2 TRAIN+DEV DONE ==="
