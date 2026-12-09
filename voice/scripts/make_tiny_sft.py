"""Tiny Halo SFT set (proof run): n-best rescoring rows built from LibriSpeech train-clean-100 canonical transcripts
(CC BY 4.0). Hypotheses are deterministic, seeded perturbations of the reference (no model-generated text).
Usage: python make_tiny_sft.py <train.clean.100 parquet> <out.jsonl> [--n 64] [--seed 1234]"""
import argparse, json, random
import pyarrow.parquet as pq

SYS = ("You are the brain of a voice assistant. The ears give you an n-best list of transcripts of the user's speech "
       "and an emotion tag. When asked for the transcript, reply with the most likely exact words, lower case.")
SUBS = {"their": "there", "there": "their", "to": "too", "two": "to", "a": "the", "the": "a", "and": "an", "in": "and",
        "of": "off", "for": "four", "your": "you're", "its": "it's", "then": "than", "were": "where", "know": "no"}
EMOS = ["neutral", "happy", "sad", "angry"]


def perturb(words, rng):
    w = list(words)
    for _ in range(rng.randint(1, 2)):
        op, i = rng.random(), rng.randrange(len(w))
        if op < 0.4 and w[i] in SUBS:
            w[i] = SUBS[w[i]]
        elif op < 0.65 and len(w) > 3:
            del w[i]
        elif op < 0.85 and i + 1 < len(w):
            w[i:i + 2] = [w[i] + w[i + 1]]
        else:
            w.insert(i, w[i])
    return " ".join(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    t = pq.read_table(a.parquet, columns=["text", "id"]).to_pylist()
    rows = rng.sample(t, a.n)
    with open(a.out, "w") as f:
        for r in rows:
            ref = r["text"].lower()
            hyps = {ref}
            while len(hyps) < 4:
                hyps.add(perturb(ref.split(), rng))
            hyps = list(hyps); rng.shuffle(hyps)
            nb = "\n".join(f"{i+1}. {h}" for i, h in enumerate(hyps))
            user = f"[ears n-best, emotion={rng.choice(EMOS)}]\n{nb}\nTranscript?"
            f.write(json.dumps({"id": r["id"], "messages": [{"role": "system", "content": SYS},
                    {"role": "user", "content": user}, {"role": "assistant", "content": ref}]}) + "\n")


main()
