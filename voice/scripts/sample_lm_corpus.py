"""T8661: uniform random sample of the decontaminated LibriSpeech LM corpus, shuffled across shards.
The source corpus is alphabetically sorted, so a contiguous prefix is NOT a fair sample; this draws every
line with probability lines_target / lines_total (seeded) and writes the result interleaved.
Usage: python sample_lm_corpus.py <shard_dir> <out.txt> <lines_target> [seed]
"""
import random
import sys
from pathlib import Path

d, out, target = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 8661)
files = sorted(p for p in d.glob("lm_*.txt"))
n = sum(sum(1 for _ in open(p)) for p in files)
p = min(1.0, target / max(1, n))
rows = []
for f in files:
    for line in open(f):
        if rng.random() < p:
            rows.append(line.rstrip("\n"))
rng.shuffle(rows)
rows = rows[:target]
out.write_text("\n".join(rows) + "\n")
print(f"lines_total {n} kept_prob {p:.5f} written {len(rows)} -> {out}")
