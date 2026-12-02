"""Build the Halo SFT corpus and the fixed NTL eval set from the 317k corpus (data/r19/own27L: host.parquet 2,699 rows
with the 539-row held fold + ext.parquet 313,235 external rows).
eval set  = 539 held-fold rows (split=held) + 1,800 ext rows, 100 per label, seed 0 (split=trainsplit); never trained on.
train set = remaining ext rows capped at --cap per label (seed 1) + host non-held rows x --host_x, as chat messages."""
import argparse, json, os, random
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--src', default='data/r19/own27L'); ap.add_argument('--out', default='data/halo')
ap.add_argument('--cap', type=int, default=8000); ap.add_argument('--host_x', type=int, default=5); ap.add_argument('--maxchars', type=int, default=2000)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
SYS = "Which AI model wrote the following passage? Answer with the model id only."
h = pd.read_parquet(f'{A.src}/host.parquet'); ex = pd.read_parquet(f'{A.src}/ext.parquet')
ex = ex[~ex.text.isin(set(h.text))].drop_duplicates('text').reset_index(drop=True)
L = sorted(h.model.unique()); assert len(L) == 18 and set(ex.model) <= set(L)
ev_ext = ex.groupby('model', group_keys=False).apply(lambda g: g.sample(100, random_state=0))
rest = ex.drop(ev_ext.index)
ev = pd.concat([h[h.held].assign(split='held')[['id', 'text', 'model', 'split']],
                ev_ext.assign(split='trainsplit', id=['ext%d' % i for i in ev_ext.index])[['id', 'text', 'model', 'split']]])
ev.to_json(f'{A.out}/ntl_eval.jsonl', orient='records', lines=True, force_ascii=False)
json.dump(L, open(f'{A.out}/labels.json', 'w'))
tr = rest.groupby('model', group_keys=False).apply(lambda g: g.sample(min(len(g), A.cap), random_state=1))
rows = [(t, m) for t, m in zip(tr.text, tr.model)] + [(t, m) for t, m in zip(h[~h.held].text, h[~h.held].model)] * A.host_x
random.Random(2).shuffle(rows)
with open(f'{A.out}/train.jsonl', 'w') as f:
    for t, m in rows:
        f.write(json.dumps({'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': t[:A.maxchars]},
                                         {'role': 'assistant', 'content': m}]}, ensure_ascii=False) + '\n')
print(json.dumps({'eval_rows': len(ev), 'held': int((ev.split == 'held').sum()), 'train_rows': len(rows),
                  'per_label': tr.model.value_counts().to_dict()}))
