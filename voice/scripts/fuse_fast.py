"""T8661 steer 19:40Z step 1, fast form: fuse saved per-hypothesis scores on the wide-32 dev lists (CPU only).

    score = ctc + sum_i w_i * lm_i_sum  + c * kenlm + d * word_count
Edit distances per hypothesis are computed once; a grid of thousands of weight sets then costs almost
nothing. Picked on the DEV MEAN. Dev lists only; test lists are never read.

Usage: python scripts/fuse_fast.py <lmsum-prefix> [<lmsum-prefix> ...] [--c 0 0.02 0.05 0.1] [--d 0 -0.1 -0.3]
          [--w 0 0.25 0.5 0.75 1 1.5] [--out file]
With one prefix the grid is over (w, c, d); with two, over (w1, w2, c, d).
"""
import argparse
import itertools
import json
import pickle
import re
from pathlib import Path

W = Path("/data/workstreams/T8661/work")
CACHE = W / "runs/lm-sft/eval_v2/_wide_dev_cache.pkl"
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


def build():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    data = {}
    for s in ("dev_clean", "dev_other"):
        rows = []
        nref = 0
        for r in map(json.loads, open(LIST.format(s=s))):
            rw = norm(r["ref"]).split()
            nref += len(rw)
            hyps, seen = [], set()
            for h in r["nbest"]:
                if norm(h["text"]) in seen:
                    continue
                seen.add(norm(h["text"]))
                hyps.append((h["text"], h["ctc"], h["lm"], len(h["text"].split()), edit(norm(h["text"]).split(), rw)))
            rows.append((r["id"], len(rw), hyps))
        data[s] = (rows, nref)
    pickle.dump(data, open(CACHE, "wb"))
    return data


def load(prefix, s):
    return {json.loads(l)["id"]: json.loads(l)["lm_sum"] for l in open(f"{prefix}.{s}.lmsum.jsonl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--w", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument("--c", nargs="+", type=float, default=[0, 0.02, 0.05, 0.1])
    ap.add_argument("--d", nargs="+", type=float, default=[0, -0.1, -0.3])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data = build()
    lm = [{s: load(p, s) for s in ("dev_clean", "dev_other")} for p in a.prefixes]
    table = []
    nw = len(a.prefixes)
    for ws in itertools.product(a.w, repeat=nw):
        for c in a.c:
            for d in a.d:
                tot = {}
                for s in ("dev_clean", "dev_other"):
                    rows, nref = data[s]
                    e = 0
                    for uid, nrw, hyps in rows:
                        if not hyps:
                            e += nrw
                            continue
                        vecs = [m[s][uid] for m in lm]
                        best = None
                        for i, (t, ctc, ken, nw_, ed) in enumerate(hyps):
                            sc = ctc + sum(w * v[i] for w, v in zip(ws, vecs)) + c * ken + d * nw_
                            if best is None or sc > best[0]:
                                best = (sc, ed)
                        e += best[1]
                    tot[s] = e / max(1, nref)
                table.append(((tot["dev_clean"] + tot["dev_other"]) / 2, ws, c, d, tot["dev_clean"], tot["dev_other"]))
    table.sort()
    print(f"fused {a.prefixes}  grid {len(table)} weight sets")
    for m, ws, c, d, dc, do in table[:8]:
        print("  mean %.4f  w=%s c=%-4g d=%-4g -> dev_clean %.4f dev_other %.4f" % (m, ws, c, d, dc, do))
    bc = min(table, key=lambda t: t[4])
    print("  best dev-clean: mean %.4f w=%s c=%g d=%g -> %.4f / %.4f" % (bc[0], bc[1], bc[2], bc[3], bc[4], bc[5]))
    if a.out:
        json.dump({"prefixes": a.prefixes, "n_sets": len(table),
                   "top": [{"mean": t[0], "w": t[1], "c": t[2], "d": t[3], "dev_clean": t[4], "dev_other": t[5]} for t in table[:15]]},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
