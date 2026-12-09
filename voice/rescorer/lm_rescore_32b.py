"""T8661 sprint r7 a1, steer 12-03 14:45Z, step 2(a): rescoring in the SHIPPED recipe's form, on dev.

The shipped VoiceEdge rescorer scores each hypothesis TEXT ON ITS OWN (no list prompt) with the SUM of its token
log-probabilities and ranks by  ctc + 0.5 * sum.  Here the same form with a Halo-side language model:

    score = ctc + w_lm * lm_sum + w_kenlm * lm          (+ optional word-insertion bonus * word_count)
    lm_sum = sum of token log-probs of the hypothesis text under the model, as plain text (BOS + text)

The model is the untrained Qwen3-4B at the pinned revision by default (--ckpt base); a LoRA checkpoint can be
given with --ckpt. No text is generated. Weights are chosen on dev-clean + dev-other ONLY. An empty ears list
counts as all-reference errors. WER = word errors / reference words, VoiceEdge normalizer.

Usage (Halo image, work/ mounted at /work):
  python scripts/lm_rescore.py --lists dev_clean dev_other --out /work/runs/rescorer-sft/lmrescore/base-8.json
  --lists-dir /work/runs/ears_nbest_wide32 --suffix nbest32d  scores the wide lists.
  --dump stores lm_sum per hypothesis for offline sweeps.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from transformers import BitsAndBytesConfig

# 4-bit nf4 weights (the 14B does not fit in bf16 beside the other jobs on this GPU)
QuantConfig = lambda: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
TOKDIR = "/work/data/hf/hub/models--Qwen--Qwen3-14B/snapshots/" + REV
LISTS = "/work/runs/ears_nbest_distinct/{s}.nbest8d.jsonl"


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


def load_rows(path):
    rows = []
    for r in map(json.loads, open(path)):
        hyps, had = [], set()
        for h in r["nbest"]:
            if norm(h["text"]) in had:
                continue
            had.add(norm(h["text"]))
            hyps.append(h)
        rows.append((r, hyps))
    return rows


def wer_of(rows, picks):
    e = nw = 0
    for (r, hyps), p in zip(rows, picks):
        rw = norm(r["ref"]).split()
        nw += len(rw)
        e += len(rw) if p is None else edit(norm(hyps[p]["text"]).split(), rw)
    return e / max(1, nw)


@torch.inference_mode()
def lm_sums(texts, tok, model, batch=16):
    """SUM of token log-probs of each text scored on its own (BOS + text), right-padded."""
    # lane-B HF Jobs copy: batches are formed in text-length order (less padding) and the sums are put back in
    # input order; each text is still scored on its own, right-padded and masked, so the math is unchanged.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    srt = [texts[i] for i in order]
    out = []
    tok.padding_side = "right"
    for k in range(0, len(srt), batch):
        t = [x if x.strip() else " " for x in srt[k:k + batch]]
        et = tok(t, return_tensors="pt", padding=True).to("cuda")
        ids, mask = et["input_ids"], et["attention_mask"]
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        sl = logits
        tgt = ids[:, 1:].unsqueeze(-1)
        lp = sl.gather(-1, tgt).squeeze(-1) - torch.logsumexp(sl, dim=-1)
        m = mask[:, 1:].float()
        out += (lp * m).sum(-1).tolist()
    res = [0.0] * len(texts)
    for i, v in zip(order, out):
        res[i] = v
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="base")
    ap.add_argument("--lists", nargs="+", default=["dev_clean", "dev_other"])
    ap.add_argument("--lists-dir", default=None, help="folder of <set>.<suffix>.jsonl; default the 8-lists")
    ap.add_argument("--suffix", default="nbest8d")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-lm", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    ap.add_argument("--w-kenlm", nargs="+", type=float, default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--w-ins", nargs="+", type=float, default=[0.0], help="insertion bonus per word")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--quant", choices=["nf4", "bf16", "int8"], default="nf4", help="bf16 on a 96 GB GPU (lane-B HF Jobs copy)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows per list (smoke only)")
    ap.add_argument("--model", default="Qwen/Qwen3-14B", help="lane-B copy: base model id (snapshot read from HF_HOME)")
    ap.add_argument("--revision", default=REV)
    a = ap.parse_args()
    TOKDIR = "/work/data/hf/hub/models--" + a.model.replace("/", "--") + "/snapshots/" + a.revision
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    tok.pad_token = tok.eos_token
    if a.quant == "int8":
        model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16, device_map="cuda",
                                                     quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    elif a.quant == "bf16":
        model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16, quantization_config=QuantConfig()).to("cuda")
    if a.ckpt != "base":
        model = PeftModel.from_pretrained(model, a.ckpt)
    model.eval()
    out = {"ckpt": a.ckpt, "model": a.model, "revision": a.revision, "form": "ctc + w_lm * lm_sum + w_kenlm * lm + w_ins * words",
          "lists_dir": a.lists_dir, "suffix": a.suffix, "normalizer": "VoiceEdge normalize()", "quant": a.quant,
          "batch": a.batch, "limit": a.limit}
    for s in a.lists:
        path = f"{a.lists_dir}/{s}.{a.suffix}.jsonl" if a.lists_dir else LISTS.format(s=s)
        rows = load_rows(path)
        if a.limit:
            rows = rows[:a.limit]
        t0 = time.perf_counter()
        texts, owner = [], []
        for i, (r, hyps) in enumerate(rows):
            for h in hyps:
                texts.append(h["text"])
                owner.append(i)
        sums = lm_sums(texts, tok, model, batch=a.batch)
        lm = [[] for _ in rows]
        for i, v in zip(owner, sums):
            lm[i].append(v)
        dt = time.perf_counter() - t0
        e1 = wer_of(rows, [0 if h else None for _, h in rows])
        grid = []
        for wl in a.w_lm:
            for wk in a.w_kenlm:
                for wi in a.w_ins:
                    picks = [max(range(len(h)), key=lambda j: h[j]["ctc"] + wl * lm[i][j] + wk * h[j]["lm"]
                                 + wi * len(h[j]["text"].split())) if h else None
                         for i, (r, h) in enumerate(rows)]
                    grid.append({"w_lm": wl, "w_kenlm": wk, "w_ins": wi, "wer": wer_of(rows, picks)})
        best = min(grid, key=lambda g: g["wer"])
        shipped = [g["wer"] for g in grid if g["w_lm"] == 0.5 and g["w_kenlm"] == 0.0 and g["w_ins"] == 0.0]
        out[s] = {"n": len(rows), "wer_ears_1best": e1, "grid": grid, "best": best,
                  "same_weights_as_shipped_0.5": shipped[0] if shipped else None, "n_hyps": len(texts), "score_s": round(dt, 1)}
        print(f"[{s}] ears1best {e1:.4f} best {best} shipped-form(0.5) {('%.4f' % shipped[0]) if shipped else 'n/a (weights not in this grid)'} "
              f"({len(texts)} hyps, {dt:.0f}s)", flush=True)
        if a.dump:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(f"{a.out}.{s}.lmsum.jsonl", "w") as f:
                for (r, h), vals in zip(rows, lm):
                    f.write(json.dumps({"id": r["id"], "lm_sum": vals, "ctc": [x["ctc"] for x in h],
                                        "lm": [x["lm"] for x in h]}) + "\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()