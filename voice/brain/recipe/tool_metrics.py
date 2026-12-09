"""Tool-call metrics on dev_toolfirst (tool-needed FIRST user turns, no call or result yet) + false-call rate on
dev_reply. usage: tool_metrics.py <evals_dir> <out.json> cand ...
call rate   : reply contains a parseable <tool_call>{"name":..., "arguments":{...}}</tool_call>
correct tool: called name == the tool the row needs
key validity: among correct-tool calls, argument keys are a non-empty subset of the tool's keys (empty for
              calendar_next_event), every value non-empty
false calls : dev_reply rows (no tool needed) whose reply contains <tool_call>"""
import json, re, sys
sys.path.insert(0, '/data/workstreams/T8661/work/hf-lane-c/gen')
from common import TOOLS
KEYS = {n: [k.strip() for k in a.split(',') if k.strip()] for n, a, _ in TOOLS}


def parse(text):
    m = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S) or re.search(r'<tool_call>\s*(\{.*\})', text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except Exception:
        return None
    return d if isinstance(d, dict) and isinstance(d.get('arguments', {}), dict) else None


ev, outp = sys.argv[1:3]
res = {}
for c in ['base'] + sys.argv[3:]:
    rows = [json.loads(l) for l in open(f'{ev}/dev_toolfirst.{c}.jsonl')]
    man = {json.loads(l)['id']: json.loads(l) for l in open(f'{ev}/../../../../data2/dev_toolfirst.jsonl')} \
        if False else {json.loads(l)['id']: json.loads(l) for l in open('/data/workstreams/T8661/work/hf-lane-c/data2/dev_toolfirst.jsonl')}
    called = correct = valid = 0
    for r in rows:
        d = parse(r['reply'])
        if not d:
            continue
        called += 1
        if d.get('name') == man[r['id']]['tool']:
            correct += 1
            a = d.get('arguments', {})
            want = KEYS[d['name']]
            ok = set(a) <= set(want) and (bool(a) or not want) and all(v not in ('', None) for v in a.values())
            valid += ok
    rep = [json.loads(l) for l in open(f'{ev}/dev_reply.{c}.jsonl')]
    n = len(rows)
    res[c] = {'rows': n, 'tool_call_rate': round(called / n, 3), 'correct_tool_rate': round(correct / n, 3),
              'arg_key_valid_rate': round(valid / n, 3), 'arg_key_valid_of_correct': round(valid / max(1, correct), 3),
              'false_call_rate_dev_reply': round(sum('<tool_call>' in x['reply'] for x in rep) / len(rep), 4)}
json.dump(res, open(outp, 'w'), indent=1)
print(json.dumps(res, indent=1))
