#!/bin/bash
# T8661 sprint r7 a1: full Halo SFT of the Qwen3 rescorer on sky's RTX 5090 (only when gpus.json says sky held).
# whitehalo==1.3.0 launcher (never `pip install halo`). Saves pip freeze (host + image), config, Halo commit, seed.
set -euo pipefail
W=/data/workstreams/T8661/work; M=$W/runs/rescorer-sft/qwen3-4b-lora16-r7.meta; mkdir -p $M
cd $W
export HF_HOME=/work/data/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
grep -q '"held"' /data/workstreams/T8661/sprints/shepherd__shepherd-016eb011b6d8c4ed__rescorer-sft-r7__a1/gpus.json || { echo "sky not held; not launching"; exit 1; }
VIRTUAL_ENV=$W/.venv-wh uv pip freeze > $M/pip-freeze-host-whitehalo.txt
$W/.venv-wh/bin/whitehalo version > $M/whitehalo-version.txt 2>&1
docker run --rm --entrypoint python halo:blackwell-1.3.0 -m pip freeze > $M/pip-freeze-image.txt 2>&1
cp configs/sft-qwen3-4b-rescore.yaml $M/config.yaml
cp data/sft/rescore/train_rescore_6639.jsonl.stats.json $M/train_rows_stats.json
git -C halo-voice rev-parse HEAD > $M/halo_commit.txt
sha256sum data/sft/rescore/train_rescore_6639.jsonl runs/ears_nbest/train_clean100_8k.nbest8.jsonl configs/sft-qwen3-4b-rescore.yaml > $M/input_sha256.txt
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv > $M/gpu.txt
date -u +%FT%TZ > $M/started_at.txt
set +e
$W/.venv-wh/bin/whitehalo launch sft configs/sft-qwen3-4b-rescore.yaml --repo $W/halo-voice --mount $W:/work \
  --env HF_HOME=/work/data/hf --env HF_HUB_OFFLINE=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env TOKENIZERS_PARALLELISM=false --env-file none --scratch none --format text
rc=$?
echo "rc=$rc" > $M/exit_code.txt; date -u +%FT%TZ > $M/finished_at.txt
nvidia-smi --query-gpu=memory.used --format=csv > $M/gpu_end.txt
exit $rc
