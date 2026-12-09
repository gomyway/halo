#!/bin/bash
# T8661: 64-distinct ears lists for the HELD-OUT sets (test-clean 2620, test-other 2939, real-world 600 + 600),
# same frozen ears, beam 200. Decoding only: the one held-out scoring run is done separately by
# scripts/run_heldout.sh on the dev-selected model. Real-world manifests carry no text in the ears input
# beyond the frozen manifests (same as the 8-list decodes).
set -uo pipefail
W=/data/workstreams/T8661/work; cd $W
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for i in $(seq 1 40); do grep -q "8B WIDE64 DONE" logs/lm_8b_wide64.log 2>/dev/null && break; sleep 15; done
O=runs/ears_nbest_wide64; mkdir -p $O
run() { echo "=== [$(date -u +%H:%M:%S)] decode $1 (64 distinct) ==="
  .venv-voice/bin/python scripts/ears_nbest.py --manifest data/evals/v1/$2 --out $O/$1.nbest64d.jsonl --nbest 64 --distinct --name $1 > $O/$1.decode.log 2>&1; echo "rc=$?"; }
run test_clean  rescore_test_clean.jsonl
run test_other rescore_test_other.jsonl
run realworld_clean rescore_realworld_clean.jsonl
run realworld_aug  rescore_realworld_aug.jsonl
(cd $O && sha256sum *.jsonl *.summary.json > MANIFEST.sha256)
echo "=== [$(date -u +%H:%M:%S)] WIDE64 HELD-OUT DECODE DONE ==="
