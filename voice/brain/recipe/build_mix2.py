"""mix2: fix the tool-call gap. Every DeepSeek-written tool row in train_mix also yields a FIRST-TURN row
[system, user, assistant(tool_call)] whose call is the LAST turn, so Qwen3's template renders it after the empty
<think></think> block, exactly the context of a live first turn with enable_thinking=False. No new text is generated:
user utterances and arguments are the DeepSeek-V4-Pro-0813 rows already in train_mix. 6 tool_ok sources per tool are
held out (removed from training entirely) and join the 40 dev tool utterances as dev_toolfirst (100 rows)."""
import hashlib, json, random
from collections import defaultdict
from pathlib import Path
L = Path('/data/workstreams/T8661/work/hf-lane-c')
rng = random.Random(8661)
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
rows = [json.loads(l) for l in open(L / 'data2/train_mix.jsonl')]
ok_by_tool = defaultdict(list)
for r in rows:
    if r['kind'] == 'tool_ok':
        ok_by_tool[r['messages'][2]['tool_calls'][0]['function']['name']].append(r)
held = set()
dev = []
for tool, rs in sorted(ok_by_tool.items()):
    for r in sorted(rs, key=lambda r: h(r['messages'][1]['content']))[:6]:
        held.add(r['id'])
        fn = r['messages'][2]['tool_calls'][0]['function']
        dev.append({'id': f'devtf-{tool}-{h(r["messages"][1]["content"]):08x}', 'kind': 'tool_first', 'tool': tool,
                    'prompt': r['messages'][1]['content'], 'ref_arguments': json.loads(fn['arguments'])})
for l in open(L / 'data2/dev_safety.jsonl'):
    r = json.loads(l)
    if r['kind'].startswith('tool_'):
        fn = r['messages'][1]['tool_calls'][0]['function']
        dev.append({'id': 'devtf-' + r['id'], 'kind': 'tool_first', 'tool': r['tool'], 'prompt': r['prompt'],
                    'ref_arguments': json.loads(fn['arguments'])})
seen_users = set()
first = []
keep = []
for r in rows:
    if r['id'] in held:
        continue
    keep.append(r)
    m = r['messages']
    if any(x.get('tool_calls') for x in m) and m[1]['content'] not in seen_users:
        seen_users.add(m[1]['content'])
        call = next(x for x in m if x.get('tool_calls'))
        first.append({'id': 'c-tool_first-' + r['id'].split('-')[-1], 'kind': 'tool_first', 'gen_model': r['gen_model'],
                      'messages': [m[0], m[1], call]})
mix2 = keep + first
rng.shuffle(mix2)
with open(L / 'data2/train_mix2.jsonl', 'w') as f:
    for r in mix2:
        f.write(json.dumps(r) + '\n')
with open(L / 'data2/dev_toolfirst.jsonl', 'w') as f:
    for r in dev:
        f.write(json.dumps(r) + '\n')
dev_users = {d['prompt'] for d in dev}
leak = sum(1 for r in mix2 for x in r['messages'] if x['role'] == 'user' and x['content'] in dev_users)
print(json.dumps({'train_mix2': len(mix2), 'tool_first_rows': len(first), 'held_out_tool_ok': len(held),
                  'dev_toolfirst': len(dev), 'dev_user_in_train': leak}))
