"""T8661 sprint r7 a1: score a rescorer checkpoint on ears n-best lists (VoiceEdge matched normalizer).

The rescorer reads the numbered n-best; its reply is matched to the hypothesis with the smallest edit distance
to the reply (ties -> the ears' own order). WER = edit distance / REFERENCE WORDS (the same denominator as
scripts/score_nbest.py). Nothing is substituted silently: a reply that is not an exact hypothesis is counted in
`reply_not_in_list`, an empty reply in `empty_replies` and scored against the ears' top hypothesis, both reported.

Usage (inside the Halo image, work/ mounted at /work; --ckpt is a path inside the container):
  python scripts/rescore_eval.py --ckpt /work/runs/rescorer-sft/qwen3-4b-lora16-r7/checkpoint-83 \
      --lists dev_clean dev_other --out /work/runs/rescorer-sft/eval/ckpt-83.json
--ckpt base scores the untrained Qwen3-4B at the pinned revision. Thinking mode is off unless --think is given.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

REV = "1cfa9a7208912126459214e8b04321603b3df60c"
TOKDIR = "/work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/" + REV
LISTS = "/work/runs/ears_nbest_distinct/{s}.nbest8d.jsonl"  # override with --lists-dir
SYS = ("You are the brain of a voice assistant. The ears give you a numbered list of candidate transcripts of the "
       "user's speech, with an emotion tag. Reply with the most likely exact words of the user, lower case, with "
       "no punctuation.")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", " ", s.lower())).strip()


def edit(a, b):
    """Levenshtein distance over word lists (same recurrence as scripts/score_nbest.py)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_rows(s, folder=None, suffix="nbest8d"):
    """(record, distinct hypotheses) per row of an ears list: <folder>/<set>.<suffix>.jsonl."""
    path = f"{folder}/{s}.{suffix}.jsonl" if folder else LISTS.format(s=s)
    rows = []
    for r in map(json.loads, open(path)):
        hyps, had = [], set()
        for h in r["nbest"]:
            if norm(h["text"]) in had:
                continue
            had.add(norm(h["text"]))
            hyps.append(h["text"])
        rows.append((r, hyps))
    return rows


def score(rows, got):
    """WER on reference words. Returns (metrics, per-row picks)."""
    e1 = er = eo = ne = nw = 0
    mism = empty = nolist = 0
    per_row = []
    for (r, hyps), gtxt in zip(rows, got):
        rw = norm(r["ref"]).split()
        nw += len(rw)
        if not hyps:
            # empty ears list: the frozen scorer (scripts/score_nbest.py) counts the whole reference as errors.
            # Same convention here so ratios share its denominator; the reply, if any, is not used.
            nolist += 1
            er += len(rw)
            e1 += len(rw)
            ne += len(rw)
            per_row.append({"id": r["id"], "chosen": "", "reply": gtxt, "ref_words": len(rw), "pick": None})
            continue
        hn = [norm(h).split() for h in hyps]
        g = norm(gtxt).split()
        if gtxt.strip():
            pick = min(range(len(hyps)), key=lambda i: (edit(hn[i], g), i))
        else:
            pick = 0
            empty += 1
        if norm(gtxt) not in [norm(h) for h in hyps]:
            mism += 1
        er += edit(hn[pick], rw)
        e1 += edit(hn[0], rw)
        eo += min(edit(h, rw) for h in hn)
        ne += edit(g, rw)
        per_row.append({"id": r["id"], "chosen": hyps[pick], "reply": gtxt, "ref_words": len(rw), "pick": pick})
    return {"n": len(rows), "n_ref_words": nw,
            "wer_rescorer": er / max(1, nw), "wer_ears_1best": e1 / max(1, nw),
            "wer_oracle_nbest": eo / max(1, nw), "wer_raw_reply": ne / max(1, nw),
            "reply_not_in_list": mism, "empty_replies": empty, "empty_lists": nolist}, per_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lists", nargs="+", default=["dev_clean", "dev_other"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--think", action="store_true", help="leave Qwen3 thinking mode on (default off)")
    ap.add_argument("--lists-dir", default="/work/runs/ears_nbest_distinct", help="folder holding <set>.nbest8d.jsonl (or .nbest32d.jsonl)")
    ap.add_argument("--suffix", default="nbest8d")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKDIR, padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16).to("cuda")
    if a.ckpt != "base":
        model = PeftModel.from_pretrained(model, a.ckpt)
    model.eval()
    out = {"ckpt": a.ckpt, "normalizer": "VoiceEdge normalize() (pipeline/40_eval)",
           "model": "Qwen/Qwen3-4B", "revision": REV, "enable_thinking": a.think,
           "max_new_tokens": a.max_new, "batch": a.batch}
    for s in a.lists:
        rows = load_rows(s, a.lists_dir, a.suffix)
        got, ntok = [""] * len(rows), 0
        audio_s = sum(r.get("dur", 0) for r, _ in rows)
        t0 = time.perf_counter()
        for k in range(0, len(rows), a.batch):
            chunk = rows[k:k + a.batch]
            prompts = []
            for r, hyps in chunk:
                if not hyps:
                    prompts.append(None)
                    continue
                lines = "\n".join(f"{i}. {t}" for i, t in enumerate(hyps, 1))
                user = f"[ears n-best, emotion={r['emotion']}]\n{lines}\nTranscript?"
                prompts.append(tok.apply_chat_template(
                    [{"role": "system", "content": SYS}, {"role": "user", "content": user}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=a.think))
            idx = [i for i, p in enumerate(prompts) if p is not None]
            if not idx:
                continue
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = g[:, enc["input_ids"].shape[1]:]
            ntok += int((gen != tok.pad_token_id).sum())
            # idx is local to the chunk; the list index is the batch offset + local index
            for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                got[k + i] = t.strip()
        dt = time.perf_counter() - t0
        m, per_row = score(rows, got)
        m.update({"gen_s": round(dt, 2), "gen_tokens": ntok, "audio_s": round(audio_s, 1),
                  "gen_rtf": round(dt / max(1, audio_s), 5), "mean_latency_s": round(dt / max(1, len(rows)), 4)})
        out[s] = m
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{a.out}.{s}.rows.jsonl", "w") as f:
            for p in per_row:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"[{s}] rescorer {m['wer_rescorer']:.4f} ears1best {m['wer_ears_1best']:.4f} oracle {m['wer_oracle_nbest']:.4f} "
              f"raw {m['wer_raw_reply']:.4f} not-in-list {m['reply_not_in_list']} empty {m['empty_replies']} "
              f"gen_s {dt:.1f} tokens {ntok}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()