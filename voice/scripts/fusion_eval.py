"""T8661 sprint r7 a1: score FUSION on ears n-best lists (steer lever a). Weights are tuned on dev only.

No text is generated. Every hypothesis gets
    llm   = the model's log-likelihood of the transcript as the assistant reply, divided by its token count
    total = llm + a * ctc + b * lm     (ctc / lm = the ears' own per-hypothesis scores, as stored in the list)
and the hypothesis with the highest total wins. An empty ears list counts as all-reference errors (the frozen
scorer's convention). Same normaliser and WER denominator (reference words) as scripts/score_nbest.py.

Usage (Halo image, work/ mounted at /work):
  python scripts/fusion_eval.py --ckpt /work/runs/rescorer-sft/qwen3-4b-lora16-r7/checkpoint-332 \
      --lists dev_clean dev_other --out /work/runs/rescorer-sft/fusion/ckpt-332.json
  --ckpt base = untrained Qwen3-4B. --dump stores per-hypothesis llm scores for offline weight sweeps.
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
LISTS = "/work/runs/ears_nbest_distinct/{s}.nbest8d.jsonl"
SYS = ("You are the brain of a voice assistant. The ears give you a numbered list of candidate transcripts of the "
       "user's speech, with an emotion tag. Reply with the most likely exact words of the user, lower case, with "
       "no punctuation.")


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


def load_rows(s):
    rows = []
    for r in map(json.loads, open(LISTS.format(s=s))):
        hyps, had = [], set()
        for h in r["nbest"]:
            if norm(h["text"]) in had:
                continue
            had.add(norm(h["text"]))
            hyps.append(h)
        rows.append((r, hyps))
    return rows


def wer_of(rows, picks):
    """WER on reference words for per-row hypothesis indexes (None = empty list)."""
    e = nw = 0
    for (r, hyps), p in zip(rows, picks):
        rw = norm(r["ref"]).split()
        nw += len(rw)
        e += len(rw) if p is None else edit(norm(hyps[p]["text"]).split(), rw)
    return e / max(1, nw)


@torch.inference_mode()
def llm_scores(prompts, targets, tok, model, batch=8):
    """Length-normalised log-likelihood of each target given its prompt (prompt left-padded, target right-padded)."""
    per_tok = []
    for k in range(0, len(prompts), batch):
        p, t = prompts[k:k + batch], targets[k:k + batch]
        tok.padding_side = "left"
        ep = tok(p, return_tensors="pt", padding=True)
        tok.padding_side = "right"
        et = tok(t, return_tensors="pt", padding=True, add_special_tokens=False)
        ids = torch.cat([ep["input_ids"], et["input_ids"]], 1).to("cuda")
        mask = torch.cat([ep["attention_mask"], et["attention_mask"]], 1).to("cuda")
        # log-likelihood without materialising the full softmax over the 151k vocabulary:
        # gather the target logit and subtract logsumexp over the vocabulary (same value, far less memory)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        start = ep["input_ids"].shape[1] - 1
        n_t = et["input_ids"].shape[1]
        sl = logits[:, start:start + n_t]
        tgt = et["input_ids"].to("cuda").unsqueeze(-1)
        lp = sl.gather(-1, tgt).squeeze(-1) - torch.logsumexp(sl, dim=-1)
        m = et["attention_mask"].to("cuda").float()
        per_tok += ((lp * m).sum(-1) / m.sum(-1).clamp(min=1)).tolist()
    tok.padding_side = "left"
    return per_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lists", nargs="+", default=["dev_clean", "dev_other"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-a", nargs="+", type=float, default=[0.0])
    ap.add_argument("--grid-b", nargs="+", type=float, default=[0.0])
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16).to("cuda")
    if a.ckpt != "base":
        model = PeftModel.from_pretrained(model, a.ckpt)
    model.eval()
    out = {"ckpt": a.ckpt, "model": "Qwen/Qwen3-4B", "revision": REV, "normalizer": "VoiceEdge normalize()"}
    for s in a.lists:
        rows = load_rows(s)
        t0 = time.perf_counter()
        flat_p, flat_t, owner = [], [], []
        for i, (r, hyps) in enumerate(rows):
            lines = "\n".join(f"{j + 1}. {h['text']}" for j, h in enumerate(hyps))
            user = "[ears n-best, emotion={}]\n{}\nTranscript?".format(r["emotion"], lines)
            p = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for h in hyps:
                flat_p.append(p)
                flat_t.append(h["text"])
                owner.append(i)
        per_tok = llm_scores(flat_p, flat_t, tok, model)
        llm = [[] for _ in rows]
        for i, v in zip(owner, per_tok):
            llm[i].append(v)
        dt = time.perf_counter() - t0
        e1 = wer_of(rows, [0 if h else None for _, h in rows])
        eo = wer_of(rows, [min(range(len(h)), key=lambda j: edit(norm(h[j]["text"]).split(), norm(r["ref"]).split()))
                           if h else None for r, h in rows])
        grid = [{"a_ctc": wa, "b_lm": wb, "wer": wer_of(rows, [
            max(range(len(h)), key=lambda j: llm[i][j] + wa * h[j]["ctc"] + wb * h[j]["lm"]) if h else None
            for i, (r, h) in enumerate(rows)])} for wa in a.grid_a for wb in a.grid_b]
        best = min(grid, key=lambda g: g["wer"]) if grid else None
        out[s] = {"n": len(rows), "wer_ears_1best": e1, "wer_oracle_nbest": eo, "grid": grid, "best": best,
                  "llm_only": next((g["wer"] for g in grid if g["a_ctc"] == 0 and g["b_lm"] == 0), None),
                  "score_s": round(dt, 1), "n_hyps": len(flat_p)}
        print(f"[{s}] ears1best {e1:.4f} oracle {eo:.4f} llm_only {out[s]['llm_only']:.4f} "
              f"best {best['a_ctc']},{best['b_lm']} -> {best['wer']:.4f} ({len(flat_p)} hyps, {dt:.0f}s)", flush=True)
        if a.dump:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(f"{a.out}.{s}.llm.jsonl", "w") as f:
                for (r, h), vals in zip(rows, llm):
                    f.write(json.dumps({"id": r["id"], "llm": vals, "ctc": [x["ctc"] for x in h],
                                        "lm": [x["lm"] for x in h]}) + "\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()