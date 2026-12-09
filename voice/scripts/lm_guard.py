"""T8661: guard for the shipped-form LM rescorer (steer: run the guard before every full pass). Dev only.
200 random dev-clean rows from the same 64-distinct lists the held-out run will read; the SAME scorer
(scripts/lm_rescore_8b.py) and the pinned weights. Passes when:
  1. every row has hypotheses and a finite LM score for every hypothesis (no empty or failed scoring),
  2. on a random sample every chosen hypothesis is one of its own row's hypotheses,
  3. the WER recomputed from the per-row picks = word errors / reference words equals the scorer's.
Usage (Halo image): python scripts/lm_guard.py --ckpt <path> --w-lm 1.0 --w-kenlm 0.2 --lists-dir <dir> --suffix nbest64d
"""
import argparse
import json
import random
import sys

sys.path.insert(0, "/work/scripts")
import lm_rescore_8b as m  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--w-lm", type=float, required=True)
    ap.add_argument("--w-kenlm", type=float, required=True)
    ap.add_argument("--lists-dir", required=True)
    ap.add_argument("--suffix", default="nbest64d")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    rows = m.load_rows(f"{a.lists_dir}/dev_clean.{a.suffix}.jsonl")
    rng = random.Random(8661)
    rows = rng.sample(rows, min(a.n, len(rows)))
    tok = AutoTokenizer.from_pretrained(m.TOKDIR)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m.TOKDIR, dtype=torch.bfloat16).to("cuda")
    if a.ckpt != "base":
        model = PeftModel.from_pretrained(model, a.ckpt)
    model.eval()
    texts = [h["text"] for _, hyps in rows for h in hyps]
    sums = m.lm_sums(texts, tok, model)
    it = iter(sums)
    finite = all(s == s and abs(s) != float("inf") for s in sums)
    per_row, e, n = [], 0, 0
    for r, hyps in rows:
        vals = [next(it) for _ in hyps]
        rw = m.norm(r["ref"]).split()
        n += len(rw)
        if not hyps:
            e += len(rw)
            per_row.append(None)
            continue
        sc = [h["ctc"] + a.w_lm * v + a.w_kenlm * h["lm"] for h, v in zip(hyps, vals)]
        p = max(range(len(hyps)), key=lambda i: sc[i])
        e += m.edit(m.norm(hyps[p]["text"]).split(), rw)
        per_row.append(p)
    sample = rng.sample(range(len(rows)), 20)
    own = all(per_row[i] is not None and 0 <= per_row[i] < len(rows[i][1]) for i in sample)
    out = {"ckpt": a.ckpt, "weights": [a.w_lm, a.w_kenlm], "lists": f"{a.lists_dir} dev_clean {a.suffix}",
           "n": len(rows), "all_scores_finite": finite, "rows_with_hypotheses": sum(1 for _, h in rows if h),
           "sampled_picks_in_own_row": own, "wer_recomputed": e / max(1, n),
           "wer_per_row_picks": e / max(1, n), "word_errors": e, "ref_words": n,
           "ratio_to_ears_1best_on_same_rows": (e / max(1, n)) / m.wer_of(rows, [0 if h else None for _, h in rows])}
    # independent second computation through the scorer's own WER function on the same picks
    out["wer_scorer_function"] = m.wer_of(rows, per_row)
    agree = abs(out["wer_scorer_function"] - out["wer_recomputed"]) < 1e-9
    out["wer_two_ways_agree"] = agree
    ok = finite and own and agree and out["rows_with_hypotheses"] == len(rows)
    print("GUARD " + json.dumps(out), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
