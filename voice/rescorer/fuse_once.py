"""T8661 audit (12-04): the ONE fusion of the pinned finalist, score = ctc + a*LM32 + e*LM8 + c*kenlm + d*words.

The same code path serves the dev reproduction check (--mode dev) and the single held-out pass (--mode heldout).
It reuses lane A's scripts/fuse_w128.py (norm, edit, load, wer_of: the VoiceEdge-normalized WER the dev grids
used) but builds rows per set WITHOUT fuse_w128.build's pickle cache (that cache is keyed by suffix only and
holds the dev sets, so it must never be read for held-out lists).

Weights come only from SELECTION_LOCK.json (pinned on dev). There is no grid and no other weight set here.
--mode heldout refuses to run if HELDOUT_RESULT.json or HELDOUT_RESULT.done already exists.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

W = Path("/data/workstreams/T8661/work")
sys.path.insert(0, str(W / "scripts"))
import fuse_w128 as fw  # noqa: E402

OUT = W / "runs/a-continuity"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build_sets(lists_dir, suffix, sets):
    """fuse_w128.build's body, per requested set, no cache."""
    data = {}
    for s in sets:
        rows, nref = [], 0
        for r in map(json.loads, open(lists_dir / f"{s}.{suffix}.jsonl")):
            rw = fw.norm(r["ref"]).split()
            nref += len(rw)
            hyps, seen = [], set()
            for h in r["nbest"]:
                t = fw.norm(h["text"])
                if t in seen:
                    continue
                seen.add(t)
                hyps.append((h["ctc"], h["lm"], len(h["text"].split()), fw.edit(t.split(), rw)))
            rows.append((r["id"], len(rw), hyps))
        data[s] = (rows, nref)
    return data


def check_alignment(s, data, lm, name):
    rows = data[s][0]
    ids = [u for u, _, _ in rows]
    assert len(ids) == len(lm), (name, s, "row count", len(ids), len(lm))
    assert set(ids) == set(lm), (name, s, "id set differs")
    n_h = 0
    for uid, _, hyps in rows:
        d = lm[uid]
        assert len(d["lm_sum"]) == len(hyps), (name, s, uid, len(d["lm_sum"]), len(hyps))
        assert np.allclose(d["ctc"], [h[0] for h in hyps]), (name, s, uid, "ctc order mismatch")
        n_h += len(hyps)
    return {"rows": len(rows), "hyps": n_h}


def picks_of(s, data, lms, wa, c, d):
    out = []
    for uid, nrw, hyps in data[s][0]:
        if not hyps:
            out.append((uid, None))
            continue
        sc = np.array([h[0] + c * h[1] + d * h[2] for h in hyps])
        for w, lm in zip(wa, lms):
            sc = sc + w * np.asarray(lm[s][uid]["lm_sum"])
        out.append((uid, int(np.argmax(sc))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "heldout"], required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--lists-dir", default=str(W / "runs/ears_nbest_w128"))
    ap.add_argument("--suffix", default="nbest128d")
    ap.add_argument("--lm32", required=True, help="dump prefix: <prefix>.<set>.lmsum.jsonl")
    ap.add_argument("--lm8", required=True, help="dump prefix: <prefix>.<set>.lmsum.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lock_path = OUT / "SELECTION_LOCK.json"
    lock = json.load(open(lock_path))
    wt = lock["finalist"]["weights_named"]
    wa, c, d = (wt["LM32"], wt["LM8"]), wt["kenlm"], wt["word_count"]
    if a.mode == "heldout":
        for p in (OUT / "HELDOUT_RESULT.json", OUT / "HELDOUT_RESULT.done"):
            if p.exists():
                sys.exit(f"REFUSED: {p} exists; the held-out sets are fused exactly once")
    lists_dir = Path(a.lists_dir)
    data = build_sets(lists_dir, a.suffix, a.sets)
    lms = [{s: fw.load(a.lm32, s) for s in a.sets}, {s: fw.load(a.lm8, s) for s in a.sets}]
    res = {"mode": a.mode, "lock": str(lock_path), "lock_sha256": sha(lock_path), "lock_at": lock["at"],
           "finalist": lock["finalist"]["name"], "score": lock["score"],
           "weights": {"LM32": wa[0], "LM8": wa[1], "kenlm": c, "word_count": d},
           "lists_dir": str(lists_dir), "suffix": a.suffix, "lm32_prefix": a.lm32, "lm8_prefix": a.lm8,
           "normalizer": "VoiceEdge normalize() as in scripts/fuse_w128.py (lower, [^a-z0-9\\s'] -> space)",
           "wer": "word edit distance / reference words; empty list = all reference words wrong",
           "ears_1best": "first distinct hypothesis of the frozen ears list (top of beam)", "sets": {}}
    for s in a.sets:
        al = {n: check_alignment(s, data, lm[s], n) for n, lm in (("LM32", lms[0]), ("LM8", lms[1]))}
        rows, nref = data[s]
        wer = fw.wer_of(s, data[s], lms, wa, c, d)
        e1 = sum((h[0][3] if h else nrw) for _, nrw, h in rows)
        picks = picks_of(s, data, lms, wa, c, d)
        e_chk = sum((rows[i][2][p][3] if p is not None else rows[i][1]) for i, (_, p) in enumerate(picks))
        assert abs(e_chk / nref - wer) < 1e-12, (s, e_chk / nref, wer)
        lf = lists_dir / f"{s}.{a.suffix}.jsonl"
        res["sets"][s] = {"n": len(rows), "n_ref_words": nref, "n_hyps": al["LM32"]["hyps"],
                          "word_errors_rescored": e_chk, "word_errors_ears_1best": e1,
                          "wer_rescored": wer, "wer_ears_1best": e1 / nref, "ratio_rescored_to_1best": wer / (e1 / nref),
                          "alignment": al, "list_sha256": sha(lf),
                          "lm32_dump_sha256": sha(f"{a.lm32}.{s}.lmsum.jsonl"),
                          "lm8_dump_sha256": sha(f"{a.lm8}.{s}.lmsum.jsonl")}
        pk = Path(a.out).parent / f"picks-{a.mode}-{s}.jsonl"
        with open(pk, "w") as f:
            for uid, p in picks:
                f.write(json.dumps({"id": uid, "pick": p}) + "\n")
        print(f"[{a.mode}] {s}: n={len(rows)} hyps={al['LM32']['hyps']} rescored WER {wer:.6f} "
              f"ears 1-best {e1 / nref:.6f} ratio {wer / (e1 / nref):.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
