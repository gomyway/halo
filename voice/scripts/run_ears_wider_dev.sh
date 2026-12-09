#!/bin/bash
# T8661: wider dev lists (64 distinct hypotheses, same frozen ears, beam 200). Dev only.
set -uo pipefail
W=/data/workstreams/T8661/work; cd $W
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
O=runs/ears_nbest_wide64; mkdir -p $O
for s in dev_clean dev_other; do
  echo "=== [$(date -u +%H:%M:%S)] decode $s (64 distinct) ==="
  .venv-voice/bin/python scripts/ears_nbest.py --manifest data/evals/v1/rescore_$s.jsonl --out $O/$s.nbest64d.jsonl \
    --nbest 64 --distinct --name $s > $O/$s.decode.log 2>&1
  echo "rc=$?"; tail -c 150 $O/$s.decode.log | tr '\r\n' '  '; echo
  .venv-voice/bin/python scripts/wide_oracle.py $O/$s.nbest64d.jsonl
done
(cd $O && sha256sum *.jsonl *.summary.json > MANIFEST.sha256)
echo "=== [$(date -u +%H:%M:%S)] WIDE64 DEV DONE ==="
