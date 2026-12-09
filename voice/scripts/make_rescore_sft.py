"""T8661 sprint r7 a1: rescorer SFT rows from the frozen ears n-best on LibriSpeech train-clean-100 only.
Source: runs/ears_nbest/train_clean100_8k.nbest8.jsonl (frozen ears, beam 200). Target: the utterance's canonical
transcript (LibriSpeech, CC BY 4.0). No model-generated text is used anywhere.

Row = system + user (numbered n-best list + 4-class emotion tag) + assistant (the transcript).
A row is kept only when (a) the reference is one of the hypotheses, so there is a correct answer to pick, and
(b) the list holds 2+ distinct hypotheses. Hypotheses that are equal after normalising are dropped (first kept).
Rows longer than --max-tokens (Qwen3 tokenizer, chat template) are dropped, never truncated.

Usage: python make_rescore_sft.py <nbest.jsonl> <out.jsonl> [--max-tokens 1536] [--tokenizer <dir>]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

TOK = "/data/ttl-180d/workstreams/T8661/work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
SYS = ("You are the brain of a voice assistant. The ears give you a numbered list of candidate transcripts of the "
       "user's speech, with an emotion tag. Reply with the most likely exact words of the user, lower case, with "
       "no punctuation.")


def norm(s: str) -> str:
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s']", " ", s.lower())).strip()
    return s


def build(r, hyps):
    lines = "\n".join(f"{i}. {h['text']}" for i, h in enumerate(hyps, 1))
    user = f"[ears n-best, emotion={r['emotion']}]\n{lines}\nTranscript?"
    return {"id": r["id"], "messages": [{"role": "system", "content": SYS},
                                         {"role": "user", "content": user},
                                         {"role": "assistant", "content": r["ref"]}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nbest")
    ap.add_argument("out")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.nbest)]
    st = Counter()
    kept, seen = [], set()
    for r in recs:
        st["rows_in"] += 1
        hyps, had = [], set()
        for h in r["nbest"]:
            k = norm(h["text"])
            if k in had:
                st["hyp_duplicate_dropped"] += 1
                continue
            had.add(k)
            hyps.append(h)
        if r["ref"] not in [h["text"] for h in hyps]:
            st["row_ref_not_in_list"] += 1
            continue
        if len(hyps) < 2:
            st["row_single_hypothesis"] += 1
            continue
        if r["id"] in seen:
            st["row_repeated_id"] += 1
            continue
        seen.add(r["id"])
        kept.append(build(r, hyps))
    st["rows_with_reference_and_choice"] = len(kept)
    if a.max_tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer or TOK)
        long = 0
        with open(a.out, "w") as f:
            for row in kept:
                n = len(tok.apply_chat_template(row["messages"], tokenize=True))
                if n > a.max_tokens:
                    long += 1
                    st["row_too_long"] += 1
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        st["rows_out"] = len(kept) - long
    st["hyps_per_row"] = round(sum(len(row["messages"][1]["content"].split("\n")) - 3 for row in kept) / max(1, len(kept)), 2)
    out = {"nbest": str(a.nbest), "max_tokens": a.max_tokens, "system_prompt": SYS, **dict(st)}
    print(json.dumps(out, indent=1))
    Path(a.out + ".stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()