#!/bin/bash
# T8661 sprint r7 a1 lever b (dev only): same frozen ears, beam 200, 32 DISTINCT hypotheses per utterance.
# Decodes dev-clean + dev-other only into runs/ears_nbest_wide32/ and prints the oracle, so the lever can be
# judged before any test list is touched. Waits for the fusion job to end (the two never share the 28 GiB).
set -uo pipefail
W=/data/workstreams/T8661/work; cd $W
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for i in $(seq 1 120); do grep -q "FUSION DONE" logs/fusion.log 2>/dev/null && break; sleep 15; done
O=runs/ears_nbest_wide32; mkdir -p $O
for s in dev_clean dev_other; do
  echo "=== [$(date -u +%H:%M:%S)] decode $s (32 distinct) ==="
  .venv-voice/bin/python scripts/ears_nbest.py --manifest data/evals/v1/rescore_$s.jsonl --out $O/$s.nbest32d.jsonl \
    --nbest 32 --distinct --name $s > $O/$s.decode.log 2>&1
  echo "rc=$? $(tail -c 200 $O/$s.decode.log | tr '\r\n' '  ')"
  .venv-voice/bin/python scripts/wide_oracle.py $O/$s.nbest32d.jsonl
done
(cd $O && sha256sum *.jsonl *.summary.json > MANIFEST.sha256)
echo "=== [$(date -u +%H:%M:%S)] WIDE32 DEV DONE ==="
