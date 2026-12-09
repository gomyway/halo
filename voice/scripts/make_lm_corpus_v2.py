"""T8661, steer 17:12Z fix: LibriSpeech LM corpus in the SAME text form as the ears hypotheses.

The first corpus (make_lm_corpus.py) wrote the VoiceEdge scoring normalisation of each line: lower case, no
apostrophes, no punctuation. The ears hypotheses are lower case, no punctuation, APOSTROPHES KEPT ("wife's"),
and the base model's loss on properly formed text is about 3.6 against 5.0 on that first corpus, so the first
domain LM learned a different text form from the one it scores.

This version writes each line lower-cased with punctuation removed except apostrophes:
  - removes every line equal to a frozen dev / test / real-world reference (compared on the scoring normaliser)
  - removes lines equal to a train-clean-100 rescoring reference and degenerate lines
  - the ORDER of the corpus is shuffled later by scripts/sample_lm_corpus.py
Usage: python make_lm_corpus_v2.py <librispeech-lm-norm.txt> <out_dir> [--lines-per-shard 1000000]
"""
import argparse
import json
import re
from pathlib import Path

W = Path("/data/workstreams/T8661/work")
SCORE = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", " ", s.lower())).strip()
FORM = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", "", s.lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--lines-per-shard", type=int, default=1_000_000)
    a = ap.parse_args()
    held = set()
    for s in ("dev_clean", "dev_other", "test_clean", "test_other", "realworld_clean"):
        held |= {SCORE(json.loads(l)["ref"]) for l in open(W / "data/evals/v1" / f"rescore_{s}.jsonl")}
    train = {SCORE(json.loads(l)["ref"]) for l in open(W / "data/sft/train_clean100_8k.jsonl")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = {"lines_in": 0, "held_out_match_removed": 0, "train_match_removed": 0, "degenerate_removed": 0,
          "kept": 0, "shards": 0, "words_kept": 0, "form": "lower case, punctuation removed, apostrophes kept"}
    shard = []
    with open(a.inp, encoding="utf-8", errors="replace") as fin:
        for line in fin:
            st["lines_in"] += 1
            k = SCORE(line)
            if k in held:
                st["held_out_match_removed"] += 1
                continue
            if k in train:
                st["train_match_removed"] += 1
                continue
            w = k.split()
            if len(w) < 4 or len(set(w)) < max(2, len(w) // 3):
                st["degenerate_removed"] += 1
                continue
            shard.append(FORM(line))
            st["words_kept"] += len(w)
            st["kept"] += 1
            if len(shard) >= a.lines_per_shard:
                (out / f"lm_{st['shards']:03d}.txt").write_text("\n".join(shard) + "\n")
                st["shards"] += 1
                shard = []
    if shard:
        (out / f"lm_{st['shards']:03d}.txt").write_text("\n".join(shard) + "\n")
        st["shards"] += 1
    st["held_out_reference_count"] = len(held)
    st["source_sha256_gz"] = (W / "data/librispeech-lm/SHA256SUMS").read_text().split()[0]
    (out / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
