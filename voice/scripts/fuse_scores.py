"""T8661 steer 19:40Z step 1: fuse per-hypothesis scores already saved on the wide-32 dev lists (CPU only).

    score = ctc + a * domainLM_sum + b * base8B_sum + c * kenlm + d * word_count
All LM terms are summed token log-probs of the hypothesis text. Weights are gridded and picked on the DEV MEAN
(dev-clean + dev-other WER / 2). Test lists are never read.
Usage: python scripts/fuse_scores.py <name-a:lmsum-prefix> [<name-b:lmsum-prefix>] [--grid quick|full]
Each prefix names files <prefix>.dev_clean.lmsum.jsonl / .dev_other.lmsum.jsonl (written by lm_rescore.py --dump).
"""
import argparse
import itertools
import json
import re
from pathlib import Path

W = Path("/data/workstreams/T8661/work")
LIST = str(W / "runs/ears_nbest_wide32") + "/{s}.nbest32d.jsonl"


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


def load(prefix):
    out = {}
    for s in ("dev_clean", "dev_other"):
        out[s] = {json.loads(l)["id"]: json.loads(l) for l in open(f"{prefix}.{s}.lmsum.jsonl")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--grid", default="quick")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    srcs = [load(p) for p in a.prefixes]
    if a.grid == "quick":
        A = B = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
        C = [0, 0.02, 0.05, 0.1]
        D = [0, -0.1, -0.3]
    else:
        A = B = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
        C = [0, 0.01, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2]
        D = [0, -0.05, -0.1, -0.2, -0.3, -0.5]
    rows = {s: [json.loads(l) for l in open(LIST.format(s=s))] for s in ("dev_clean", "dev_other")}
    best, table = None, []
    combos = list(itertools.product(A, B, C, D)) if len(srcs) == 2 else [(x, 0.0, c, d) for x, c, d in itertools.product(A, C, D)]
    for w in combos:
        wa, wb, wc, wd = w
        tot = {}
        for s in ("dev_clean", "dev_other"):
            e = n = 0
            for r in rows[s]:
                rw = norm(r["ref"]).split()
                n += len(rw)
                hyps, seen = [], set()
                for h in r["nbest"]:
                    if norm(h["text"]) in seen:
                        continue
                    seen.add(norm(h["text"]))
                    hyps.append(h)
                if not hyps:
                    e += len(rw)
                    continue
                sa, sb = srcs[0][s][r["id"]]["lm_sum"], (srcs[1][s][r["id"]]["lm_sum"] if len(srcs) > 1 else [0.0] * len(hyps))
                sc = [h["ctc"] + wa * sa[i] + wb * sb[i] + wc * h["lm"] + wd * len(h["text"].split()) for i, h in enumerate(hyps)]
                p = max(range(len(hyps)), key=lambda i: sc[i])
                e += edit(norm(hyps[p]["text"]).split(), rw)
            tot[s] = e / max(1, n)
        m = (tot["dev_clean"] + tot["dev_other"]) / 2
        table.append((m, w, tot["dev_clean"], tot["dev_other"]))
        if best is None or m < best[0]:
            best = table[-1]
    table.sort()
    print(f"models fused: {a.prefixes}")
    for m, w, dc, do in table[:8]:
        print("  mean %.4f  a=%-4g b=%-4g c=%-4g d=%-4g  -> dev_clean %.4f dev_other %.4f" % (m, *w, dc, do))
    bc = min(table, key=lambda t: t[2])
    print("  best dev-clean: mean %.4f a=%g b=%g c=%g d=%g -> %.4f / %.4f" % (bc[0], *bc[1], bc[2], bc[3]))
    if a.out:
        json.dump({"prefixes": a.prefixes, "grid": a.grid, "best_dev_mean": {"weights": best[1], "dev_clean": best[2], "dev_other": best[3], "mean": best[0]},
                   "top": [{"mean": t[0], "weights": t[1], "dev_clean": t[2], "dev_other": t[3]} for t in table[:12]]},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
