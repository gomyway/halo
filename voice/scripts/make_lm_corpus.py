"""T8661 sprint r7 a1, steer 14:45Z step 2(b): training text for a LibriSpeech-domain language model.

Source: OpenSLR 11 librispeech-lm-norm.txt (public text corpus, 40.4M lines, upper case; sha256 in
data/librispeech-lm/SHA256SUMS). No generated text.
Removes, before anything is trained on:
  - every line equal (VoiceEdge normalised) to a reference of the frozen dev, test or real-world sets
  - every line equal to a reference of the 8k train-clean-100 rescoring rows (they are training data for the
    other model; keeping them would let this LM see those transcripts, which is allowed but is not intended here)
  - degenerate lines (fewer than 4 words, or "A A A ..." style)
Writes lowercase shards of --lines-per-shard lines. Deterministic; seed only used for the shard shuffle.
Usage: python make_lm_corpus.py <in.txt> <out_dir> [--lines-per-shard 1000000] [--max-lines 0]
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

W = Path("/data/workstreams/T8661/work")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", " ", s.lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--lines-per-shard", type=int, default=1000000)
    ap.add_argument("--max-lines", type=int, default=0)
    a = ap.parse_args()
    held = set()
    for s in ("dev_clean", "dev_other", "test_clean", "test_other", "realworld_clean"):
        held |= {norm(json.loads(l)["ref"]) for l in open(W / "data/evals/v1" / f"rescore_{s}.jsonl")}
    train = {norm(json.loads(l)["ref"]) for l in open(W / "data/sft/train_clean100_8k.jsonl")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = {"lines_in": 0, "held_out_match_removed": 0, "train_match_removed": 0, "degenerate_removed": 0,
          "kept": 0, "shards": 0, "words_kept": 0}
    kept = []
    shard = []
    n = 0
    f = None
    with open(a.inp, encoding="utf-8", errors="replace") as fin:
        for line in fin:
            st["lines_in"] += 1
            k = norm(line)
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
            shard.append(k)
            st["words_kept"] += len(w)
            st["kept"] += 1
            if len(shard) >= a.lines_per_shard:
                p = out / f"lm_{st['shards']:03d}.txt"
                p.write_text("\n".join(shard) + "\n")
                st["shards"] += 1
                shard = []
            if a.max_lines and st["kept"] >= a.max_lines:
                break
    if shard:
        p = out / f"lm_{st['shards']:03d}.txt"
        p.write_text("\n".join(shard) + "\n")
        st["shards"] += 1
    st["held_out_reference_count"] = len(held)
    st["source_sha256_gz"] = (W / "data/librispeech-lm/SHA256SUMS").read_text().split()[0]  # recorded at download
    (out / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
