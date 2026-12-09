"""T8661 sprint r7 a1, steer 17:12Z step 1: is the packed training text broken?

Reports, for the UNTRAINED Qwen3-4B at the pinned revision, on the first 200 packed training sequences:
  - mean next-token loss on the pack (labels = input ids shifted, as a plain causal LM would be trained)
  - the same for the raw JSONL lines of those samples re-tokenized here (reference value)
  - how many tokens are BOS / EOS / pad / special, and the share of tokens that are EOS
Decodes two packs so the text can be read.
Usage (Halo image): python scripts/pack_probe.py --packed /work/data/librispeech-lm/train/packed_8m
"""
import argparse
import json

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "1cfa9a7208912126459214e8b04321603b3df60c"
TOKDIR = "/work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/" + REV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--raw", default="/work/data/librispeech-lm/train/jsonl_8m/lm_train_8m.jsonl")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    ds = load_from_disk(a.packed)
    split = ds["train"] if hasattr(ds, "keys") and "train" in ds else ds
    print("columns", split.column_names, "rows", len(split), flush=True)
    ids_col = "input_ids"
    eos_ids = tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id]
    special = {"BOS": [tok.bos_token_id], "EOS": eos_ids, "PAD": [tok.pad_token_id]}
    counts = {"BOS": 0, "EOS": 0, "PAD": 0}
    total = 0
    model = AutoModelForCausalLM.from_pretrained(TOKDIR, dtype=torch.bfloat16).to("cuda").eval()
    loss_p, n_p = 0.0, 0
    loss_eos, n_eos, loss_txt, n_txt = 0.0, 0, 0.0, 0
    with torch.inference_mode():
        for k in range(a.n):
            ids = torch.tensor(split[k][ids_col], dtype=torch.long)
            for name, tl in special.items():
                for t in tl:
                    if t is not None:
                        counts[name] += int((ids == t).sum())
            total += ids.numel()
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            ids = ids.to("cuda")
            logits = model(input_ids=ids).logits[:, :-1]
            tgt = ids[:, 1:]
            lp = logits.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            loss_p += float(lp.sum())
            n_p += int(tgt.numel())
            is_e = torch.zeros_like(tgt, dtype=torch.bool)
            for t in eos_ids:
                is_e |= tgt == t
            loss_eos += float(lp[is_e].sum()); n_eos += int(is_e.sum())
            loss_txt += float(lp[~is_e].sum()); n_txt += int((~is_e).sum())
    print(f"packed: {a.n} sequences, {total} tokens, special {counts}, EOS share {counts['EOS'] / max(1, total):.4f}")
    print(f"BASE loss on packed train sequences (labels = input ids shifted): {-loss_p / max(1, n_p):.4f}")
    print(f"  on EOS-target positions: {-loss_eos / max(1, n_eos):.4f} (n={n_eos}) | on text positions only: {-loss_txt / max(1, n_txt):.4f} (n={n_txt})")
    for k in (0, 1):
        ids = split[k][ids_col]
        print(f"--- pack {k}: {len(ids)} tokens; seq_lengths {split[k].get('seq_lengths')}")
        print("HEAD:", repr(tok.decode(ids[:60])))
        print("TAIL:", repr(tok.decode(ids[-60:])))
    # reference: the raw lines tokenized here as plain text, small batches, with and without a trailing EOS
    lines = []
    with open(a.raw) as f:
        for i, l in enumerate(f):
            if i >= a.n:
                break
            lines.append(json.loads(l)["text"])
    for mode in ("no_eos", "eos"):
        tot, cnt = 0.0, 0
        with torch.inference_mode():
            for k in range(0, len(lines), 16):
                enc = tok(lines[k:k + 16], return_tensors="pt", padding=True, truncation=True, max_length=256)
                ids, mask = enc["input_ids"].to("cuda"), enc["attention_mask"].to("cuda")
                if mode == "eos":
                    ids = torch.cat([ids, torch.full((ids.shape[0], 1), eos_ids[0], device="cuda", dtype=ids.dtype)], 1)
                    mask = torch.cat([mask, torch.ones((mask.shape[0], 1), device="cuda", dtype=mask.dtype)], 1)
                logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                tgt = ids[:, 1:]
                lp = logits.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                m = mask[:, 1:].float()
                tot += float((lp * m).sum()); cnt += int(m.sum())
        print(f"REFERENCE loss on {len(lines)} raw lines tokenized here, mode {mode}: {-tot / max(1, cnt):.4f}")
    print("RAW head:", repr(lines[0][:120]))
    print("RAW ids[:8]:", ids[0, :8].tolist())


if __name__ == "__main__":
    main()