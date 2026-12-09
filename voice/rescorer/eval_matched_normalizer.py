"""T8661: re-score the LOCKED held-out picks with both normalizers (pipeline/40_eval style).

matched: Whisper EnglishTextNormalizer (openai-whisper 20250625) on refs and picked hypotheses, as VoiceEdge
  scored its published 0.0254 / 0.0692 (ext/VoiceEdge/pipeline/40_eval/eval_whisper_normalizer.py).
strict:  VoiceEdge basic normalize() (lower, [^a-z0-9\\s'] -> space, collapse), the form of HELDOUT_RESULT.json.
Corpus WER = summed word edit distance / summed reference words. No pick, weight or list is changed: each pick
indexes the distinct (strict-normalized, first occurrence) hypotheses of its n-best row, as fuse_once.py built them.

usage: python eval_matched_normalizer.py --lists runs/ears_nbest_w128 --suffix nbest128d \
         --picks runs/a-continuity/audit --whisper-path <dir holding whisper/normalizers> --out OUT.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

SETS = ('test_clean', 'test_other', 'realworld_clean', 'realworld_aug')


def strict(s):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lists', required=True)
    ap.add_argument('--suffix', default='nbest128d')
    ap.add_argument('--picks', required=True)
    ap.add_argument('--whisper-path', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(Path(a.whisper_path) / 'whisper'), str(Path(a.whisper_path))]   # + regex, more_itertools
    from normalizers import EnglishTextNormalizer   # whisper/normalizers without importing torch
    matched = EnglishTextNormalizer()
    res = {}
    for s in SETS:
        picks = {}
        for r in map(json.loads, open(Path(a.picks) / f'picks-heldout-{s}.jsonl')):
            picks[r['id']] = r['pick']
        tot = {k: {'errors': 0, 'ref_words': 0, 'e1': 0} for k in ('strict', 'whisper')}
        n = 0
        for r in map(json.loads, open(Path(a.lists) / f'{s}.{a.suffix}.jsonl')):
            hyps, seen = [], set()
            for h in r['nbest']:
                t = strict(h['text'])
                if t not in seen:
                    seen.add(t)
                    hyps.append(h['text'])
            pick = picks.pop(r['id'])
            raw = hyps[pick] if hyps else ''
            top = hyps[0] if hyps else ''
            for k, norm in (('strict', strict), ('whisper', matched)):
                rw = norm(r['ref']).split()
                tot[k]['ref_words'] += len(rw)
                tot[k]['errors'] += edit(norm(raw).split(), rw) if hyps else len(rw)
                tot[k]['e1'] += edit(norm(top).split(), rw) if hyps else len(rw)
            n += 1
        if picks:
            raise SystemExit(f'{s}: {len(picks)} picks have no n-best row')
        res[s] = {'n': n}
        for k, t in tot.items():
            res[s][k] = {'rescored_wer': t['errors'] / t['ref_words'], 'ears_1best_wer': t['e1'] / t['ref_words'],
                         'ref_words': t['ref_words'], 'errors': t['errors']}
        print(s, n, {k: round(res[s][k]['rescored_wer'], 6) for k in tot}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
