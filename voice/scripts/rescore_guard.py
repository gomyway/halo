"""T8661 sprint r7 a1: cheap guard before any full pass (owner steer, 12-03). Runs on about 200 dev-clean rows only.

It runs the real scorer path (scripts/rescore_eval.py: same prompt, batching, decoding) on a slice of dev-clean
and stops the caller if any of these fail:
  1. empty replies            = 0
  2. every reply (random sample) is one of its OWN row's hypotheses
  3. base-model WER between the list oracle and the ears 1-best
  4. WER = word errors / reference words (recomputed here from the per-row picks)
Exit code 0 = pass, 1 = fail, 2 = could not run.

Usage (Halo image): python scripts/rescore_guard.py --ckpt base|<path> [--n 200]
"""
import argparse
import json
import random
import sys

sys.path.insert(0, "/work/scripts")
import rescore_eval as m  # noqa: E402  (norm, edit, load_rows, score, SYS, TOKDIR, REV)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="base")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=8661)
    ap.add_argument("--lists-dir", default=None)
    ap.add_argument("--suffix", default="nbest8d")
    a = ap.parse_args()
    rows = m.load_rows("dev_clean", a.lists_dir, a.suffix)
    rng = random.Random(a.seed)
    rows = rng.sample(rows, min(a.n, len(rows)))
    tok = AutoTokenizer.from_pretrained(m.TOKDIR, padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m.TOKDIR, dtype=torch.bfloat16).to("cuda")
    if a.ckpt != "base":
        model = PeftModel.from_pretrained(model, a.ckpt)
    model.eval()
    got, ntok = [""] * len(rows), 0
    for k in range(0, len(rows), a.batch):
        chunk = rows[k:k + a.batch]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": m.SYS}, {"role": "user", "content": "[ears n-best, emotion={}]\n{}\nTranscript?".format(
                r["emotion"], "\n".join(f"{i}. {t}" for i, t in enumerate(h, 1)))}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) if h else None for r, h in chunk]
        idx = [i for i, p in enumerate(prompts) if p is not None]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = g[:, enc["input_ids"].shape[1]:]
        ntok += int((gen != tok.pad_token_id).sum())
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            got[k + i] = t.strip()
    met, per_row = m.score(rows, got)
    checks = {}
    checks["empty_replies_zero"] = met["empty_replies"] == 0
    sample = rng.sample(range(len(rows)), 20)
    own = [m.norm(got[i]) in [m.norm(h) for h in rows[i][1]] for i in sample if rows[i][1]]
    checks["reply_in_own_row_list"] = all(own)
    checks["reply_in_own_row_list_detail"] = f"{sum(own)}/{len(own)} of 20 sampled"
    checks["not_in_list"] = met["reply_not_in_list"]
    lo, hi = met["wer_oracle_nbest"], met["wer_ears_1best"]
    checks["base_wer_between_oracle_and_ears_1best"] = lo <= met["wer_rescorer"] <= hi
    checks["wer_recomputed"] = met["wer_rescorer"]
    # independent recompute from the per-row picks: sum of word errors / sum of reference words
    err = sum(m.edit(m.norm(p["chosen"]).split(), m.norm(r["ref"]).split()) if p["pick"] is not None
              else p["ref_words"] for p, (r, _) in zip(per_row, rows))
    words = sum(p["ref_words"] for p in per_row)
    checks["wer_equals_word_errors_over_ref_words"] = abs(err / max(1, words) - met["wer_rescorer"]) < 1e-9
    checks["word_errors"] = err
    checks["ref_words"] = words
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    out = {"ckpt": a.ckpt, "lists": a.lists_dir or "default", "n": len(rows), "dev_slice": f"dev_clean random {len(rows)} rows, seed {a.seed}",
           "wer_rescorer": met["wer_rescorer"], "wer_oracle_nbest": lo, "wer_ears_1best": hi,
           "wer_raw_reply": met["wer_raw_reply"], "empty_replies": met["empty_replies"],
           "reply_not_in_list": met["reply_not_in_list"], "gen_tokens": ntok, "checks": checks, "pass": ok}
    print("GUARD " + json.dumps(out), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()