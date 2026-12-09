"""T8661 sprint r7 a1 lever b: oracle and 1-best WER of a WIDE distinct n-best list, against the 8-best list.

VoiceEdge normalizer, WER = word errors / reference words, an empty list = all reference words wrong.
Prints, per set: hypotheses per utterance, 1-best WER (must equal the 8-list's), oracle WER at the top-8,
top-16 and top-32 hypotheses, and how many rows hold the exact reference.
Usage: python scripts/wide_oracle.py runs/ears_nbest_wide32/dev_clean.nbest32d.jsonl [...]
"""
import json
import re
import sys


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", " ", s.lower())).strip()


def edit(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer_at(rows, k):
    e = n = 0
    for r in rows:
        rw = norm(r["ref"]).split()
        n += len(rw)
        hyps = [norm(h["text"]).split() for h in r["nbest"][:k]]
        e += len(rw) if not hyps else min(edit(h, rw) for h in hyps)
    return e / max(1, n)


def main():
    for p in sys.argv[1:]:
        rows = [json.loads(l) for l in open(p)]
        n_hyps = sum(len(r["nbest"]) for r in rows)
        one = wer_at(rows, 1)
        exact = sum(1 for r in rows if any(norm(h["text"]) == norm(r["ref"]) for h in r["nbest"]))
        print(f"{p}: n {len(rows)} hyps/utt {n_hyps / len(rows):.2f} "
              f"1-best {one:.4f} oracle@8 {wer_at(rows, 8):.4f} oracle@16 {wer_at(rows, 16):.4f} "
              f"oracle@32 {wer_at(rows, 32):.4f} oracle@64 {wer_at(rows, 64):.4f} rows_with_exact_ref {exact}", flush=True)


if __name__ == "__main__":
    main()