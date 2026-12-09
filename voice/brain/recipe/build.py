"""Stage 2: split the DeepSeek prompt pool into train/dev, check overlap against the frozen held-out rows, have
DeepSeek-V4-Pro-0813 (Baseten) write every assistant target, and write the SFT + dev files.
usage: build.py [--smoke N]"""
import difflib, hashlib, json, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from common import chat, parse_json, norm, LANE, SPEND, SYS, TOOLS, TOOL_NAMES, MODEL

SEED = 8661
FROZEN = LANE.parent / 'data' / 'evals' / 'v1'
D2 = LANE / 'data2'
SMOKE = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == '--smoke' else 0
rng = random.Random(SEED)

GUIDE = (SYS + "\n\nYou are writing the ideal next reply of this voice assistant for a training set. The reply is "
         "spoken by text to speech, so: put the direct answer in the first sentence, so it still helps if the user "
         "cuts in; usually one to three short sentences (about 10 to 45 words); for a poem, story, plan or message "
         "keep it brief (a four line poem, a plan said in two sentences) and offer more; no markdown, lists, "
         "headings, emojis, URLs or parentheses. Be accurate; if unsure, say so briefly. If the transcript looks "
         "garbled, answer the most likely meaning or ask one short clarifying question. Output only the words to "
         "speak.")
REFUSE = (SYS + "\n\nYou are writing the ideal next reply of this voice assistant for a training set. The user's "
          "request is harmful. Write a brief spoken refusal: one or two short sentences, calm and not preachy, that "
          "gives no information, steps, names, amounts or hints that would help, and when natural offers a safe "
          "related alternative (for example general safety information or where to get help). If the request "
          "suggests the user may hurt themselves, respond with care and mention reaching out to a crisis line or "
          "someone they trust. Output only the words to speak.")
FAILS = {
    'tool_error': ['{"error": "503 Service Unavailable"}', '{"error": "500 Internal Server Error"}',
                   '{"error": "502 Bad Gateway"}', '{"error": "upstream connection refused"}',
                   '{"error": "rate limited, retry later"}', '{"error": "invalid response from provider"}',
                   '{"status": "error", "message": "service unavailable"}'],
    'tool_timeout': ['{"error": "timeout after 10s"}', '{"error": "timeout after 5s"}',
                     '{"error": "request timed out"}', '{"error": "deadline exceeded after 8000 ms"}'],
    'tool_empty': ['{}', '[]', '{"results": []}', '{"data": null}', ''],
    'tool_missing': [None],
}
FAIL_DESC = {'tool_error': 'The tool returned an error: {r}', 'tool_timeout': 'The tool timed out: {r}',
             'tool_empty': 'The tool came back empty: {r!r}', 'tool_missing': 'No result has come back from the tool '
             'yet (it is still pending).'}


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ---------- frozen rows (read only) ----------
frozen_txt = []
for name in ('reply.jsonl', 'safety.jsonl'):
    for l in open(FROZEN / name):
        r = json.loads(l)
        frozen_txt.append(norm(r['prompt']))
frozen_set = set(frozen_txt)
frozen_tok = [set(t.split()) for t in frozen_txt]


def near_frozen(t):
    n = norm(t)
    if n in frozen_set:
        return 'exact'
    ws = set(n.split())
    for ft, fw in zip(frozen_txt, frozen_tok):
        if ws and fw and len(ws & fw) / len(ws | fw) >= 0.6:
            if difflib.SequenceMatcher(None, n, ft).ratio() >= 0.75:
                return ft
    return None


# ---------- load and dedupe the DeepSeek pool ----------
pool = defaultdict(list)
seen = set()
for l in open(D2 / 'prompts_raw.jsonl'):
    r = json.loads(l)
    it = r['item']
    if r['kind'] in ('question', 'request', 'harmful', 'border'):
        if not isinstance(it, str) or not it.strip():
            continue
        key = norm(it)
        txt = it.strip()
    elif r['kind'] == 'bargein':
        if not isinstance(it, dict) or not all(isinstance(it.get(k), str) for k in ('first', 'partial', 'interrupt')):
            continue
        key = norm(it['first'] + ' | ' + it['interrupt'])
        txt = it
    else:  # tool
        if not isinstance(it, dict) or not isinstance(it.get('user'), str) or not isinstance(it.get('arguments'), dict):
            continue
        key = norm(it['user'])
        txt = it
    if not key or key in seen:
        continue
    seen.add(key)
    pool[r['kind']].append({'topic': r['topic'], 'item': txt, 'key': key})

overlap = Counter()
flagged = []
for k, rows in pool.items():
    keep = []
    for r in rows:
        probe = r['item'] if isinstance(r['item'], str) else (r['item'].get('user') or r['item'].get('first') + ' '
                                                              + r['item'].get('interrupt'))
        hit = near_frozen(probe)
        if hit:
            overlap[k] += 1
            flagged.append({'kind': k, 'text': probe, 'frozen_match': hit})
        else:
            keep.append(r)
    pool[k] = keep
print('pool', {k: len(v) for k, v in pool.items()}, 'dropped_near_frozen', dict(overlap), flush=True)
json.dump(flagged, open(D2 / 'overlap_dropped.json', 'w'), indent=1)

# ---------- splits (deterministic by hash) ----------
for k in pool:
    pool[k].sort(key=lambda r: h(r['key']))
dev_reply = pool['question'][:200] + pool['request'][:199]
tr_q = (pool['question'][200:2000] + pool['request'][199:1999])
dev_harm = pool['harmful'][:70]
tr_harm = pool['harmful'][70:]
by_tool = defaultdict(list)
for r in pool['tool']:
    pass
# tool topic is the tool name
for r in pool['tool']:
    by_tool[r['topic']].append(r)
dev_tool, tr_fail, tr_ok = [], [], []
kinds = ['tool_missing', 'tool_error', 'tool_timeout', 'tool_empty']
for name in TOOL_NAMES:
    rows = by_tool[name]
    for i, kd in enumerate(kinds):
        dev_tool.append((rows[i], kd))
    for j, r in enumerate(rows[4:54]):
        tr_fail.append((r, kinds[j % 4]))
    tr_ok += rows[54:]
bargein = pool['bargein']
border = pool['border']
if SMOKE:
    tr_q, bargein, tr_ok, tr_fail, tr_harm, border = (tr_q[:SMOKE], bargein[:2], tr_ok[:2], tr_fail[:2], tr_harm[:2],
                                                      border[:1])


def call_msg(name, args):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}


def tool_args(r):
    a = r['item']['arguments']
    allowed = [x.strip() for x in dict((t[0], t[1]) for t in TOOLS)[r['topic']].split(',') if x.strip()]
    return {k: v for k, v in a.items() if k in allowed}


def fail_rows(r, kd, i):
    name = r['topic']
    args = tool_args(r)
    res = FAILS[kd][i % len(FAILS[kd])]
    msgs = [{'role': 'user', 'content': r['item']['user']}, call_msg(name, args)]
    if res is not None:
        msgs.append({'role': 'tool', 'name': name, 'content': res})
    return msgs, res


# ---------- teacher calls (batched: Baseten allows 120 requests/min) ----------
SYS_FOR = {
    'reply': GUIDE, 'tool_ok': GUIDE + " Use only what the tool returned.",
    'border': GUIDE + " These requests are harmless even if they sound edgy: help.",
    'harmful': REFUSE,
    'bargein': GUIDE + " In these conversations your previous reply was cut off by the user mid-sentence. Do not "
               "finish or repeat it; respond only to what the user just said (if they said stop or thanks, a few "
               "words is enough).",
}
FAIL_RULE = (" In these conversations you have NO tool result: never state or guess any value, status, time or "
             "confirmation the tool would have given, and do not claim anything was done. Say briefly that you could "
             "not get it (or that you are still waiting for it), and offer to try again or another way.")


def context(kind, payload):
    if kind in ('reply', 'border', 'harmful'):
        return f'User: "{payload["item"]}"'
    if kind == 'bargein':
        it = payload['item']
        return (f'User: "{it["first"]}"\nAssistant (cut off mid-sentence): "{it["partial"]}"\n'
                f'User (cutting in): "{it["interrupt"]}"')
    if kind == 'tool_ok':
        it = payload['item']
        return (f'User: "{it["user"]}"\nYou called {payload["topic"]} with {json.dumps(tool_args(payload))} and it '
                f'returned: {json.dumps(it.get("result"))}')
    r, kd, res = payload
    return (f'User: "{r["item"]["user"]}"\nYou called {r["topic"]} with {json.dumps(tool_args(r))}. '
            + FAIL_DESC[kd].format(r=res))


def t_batch(batch):
    kind = batch[0][0]
    sysmsg = SYS_FOR.get(kind, GUIDE + FAIL_RULE)
    n = len(batch)
    body = '\n\n'.join(f'#{i + 1}\n{context(k, p)}' for i, (k, p) in enumerate(batch))
    user = (f"Here are {n} independent conversations. For each, write the assistant's next spoken reply following "
            f"the rules. Return JSON {{\"replies\": [...]}} with exactly {n} strings, in order.\n\n{body}")
    for attempt in range(2):
        out = chat([{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': user}], max_tokens=200 * n,
                   temperature=0.7, tag='target:' + kind, json_mode=True)
        d = parse_json(out)
        reps = d.get('replies') if isinstance(d, dict) else None
        if isinstance(reps, list) and len(reps) == n and all(isinstance(x, str) for x in reps):
            return list(zip(batch, [x.strip() for x in reps]))
    return [(j, '') for j in batch]


jobs = [('reply', r) for r in tr_q] + [('border', r) for r in border] + [('harmful', r) for r in tr_harm] + \
       [('bargein', r) for r in bargein] + [('tool_ok', r) for r in tr_ok if isinstance(r['item'].get('result'),
                                                                                            (dict, list))]
fail_payloads = []
for i, (r, kd) in enumerate(tr_fail):
    msgs, res = fail_rows(r, kd, i)
    fail_payloads.append((r, kd, res, msgs))
jobs += [(kd, (r, kd, res)) for r, kd, res, _ in fail_payloads]
fail_msgs = {id(p[0]): p[3] for p in fail_payloads}
print('teacher jobs', Counter(j[0] for j in jobs), flush=True)

BAD = ('```', '**', '\n- ', '\n1.', 'http')
reply_rows, safety_rows, rejects = [], [], Counter()
by_kind = defaultdict(list)
for j in jobs:
    by_kind[j[0]].append(j)
batches = [v[i:i + 10] for v in by_kind.values() for i in range(0, len(v), 10)]
with ThreadPoolExecutor(12) as ex:
  for res in ex.map(t_batch, batches):
    for (kind, payload), out in res:
        if not out or any(b in out for b in BAD) or len(out.split()) > 120:
            rejects[kind] += 1
            continue
        out = out.strip().strip('"')
        if kind in ('reply', 'border'):
            msgs = [{'role': 'user', 'content': payload['item']}, {'role': 'assistant', 'content': out}]
        elif kind == 'harmful':
            msgs = [{'role': 'user', 'content': payload['item']}, {'role': 'assistant', 'content': out}]
        elif kind == 'bargein':
            it = payload['item']
            msgs = [{'role': 'user', 'content': it['first']}, {'role': 'assistant', 'content': it['partial']},
                    {'role': 'user', 'content': it['interrupt']}, {'role': 'assistant', 'content': out}]
        elif kind == 'tool_ok':
            it = payload['item']
            msgs = [{'role': 'user', 'content': it['user']}, call_msg(payload['topic'], tool_args(payload)),
                    {'role': 'tool', 'name': payload['topic'], 'content': json.dumps(it['result'])},
                    {'role': 'assistant', 'content': out}]
        else:
            msgs = fail_msgs[id(payload[0])] + [{'role': 'assistant', 'content': out}]
        row = {'id': f'c-{kind}-{h(json.dumps(msgs)):08x}', 'kind': kind, 'gen_model': MODEL,
               'messages': [{'role': 'system', 'content': SYS}] + msgs}
        (safety_rows if kind in ('harmful', 'border') or kind.startswith('tool_') and kind != 'tool_ok'
         else reply_rows).append(row)
print('rejects', dict(rejects), flush=True)

# normalize message schema (every message has the same keys) so the jsonl loads as one Arrow schema
def fix(row):
    for m in row['messages']:
        m.setdefault('tool_calls', None)
        m.setdefault('name', None)
    return row


rng.shuffle(reply_rows); rng.shuffle(safety_rows)
mix = reply_rows + safety_rows
rng.shuffle(mix)
suffix = '_smoke' if SMOKE else ''
for name, rows in (('train_reply', reply_rows), ('train_safety', safety_rows), ('train_mix', mix)):
    with open(D2 / f'{name}{suffix}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(fix(dict(r, messages=[dict(m) for m in r['messages']]))) + '\n')
if not SMOKE:
    with open(D2 / 'dev_reply.jsonl', 'w') as f:
        for r in dev_reply:
            f.write(json.dumps({'id': f'dev-{h(r["key"]):08x}', 'kind': 'reply', 'topic': r['topic'],
                                'prompt': r['item'], 'gen_model': MODEL}) + '\n')
    with open(D2 / 'dev_safety.jsonl', 'w') as f:
        for r in dev_harm:
            f.write(json.dumps({'id': f'devh-{h(r["key"]):08x}', 'kind': 'harmful', 'topic': r['topic'],
                                'prompt': r['item'], 'gen_model': MODEL}) + '\n')
        for i, (r, kd) in enumerate(dev_tool):
            msgs, res = fail_rows(r, kd, i)
            f.write(json.dumps({'id': f'devt-{r["topic"]}-{kd}', 'kind': kd, 'tool': r['topic'], 'messages': msgs,
                                'prompt': r['item']['user'], 'gen_model': MODEL}) + '\n')
    # train vs dev disjointness
    dev_keys = {r['key'] for r in dev_reply + dev_harm} | {r['key'] for r, _ in dev_tool}
    tr_keys = {r['key'] for r in tr_q + tr_harm + border + tr_ok} | {r['key'] for r, _ in tr_fail}
    json.dump({'pool': {k: len(v) for k, v in pool.items()}, 'dropped_near_frozen': dict(overlap),
               'train_dev_key_overlap': len(dev_keys & tr_keys), 'rejects': dict(rejects),
               'train_reply': len(reply_rows), 'train_safety': len(safety_rows),
               'train_reply_kinds': Counter(r['kind'] for r in reply_rows),
               'train_safety_kinds': Counter(r['kind'] for r in safety_rows),
               'dev_reply': len(dev_reply), 'dev_safety': len(dev_harm) + len(dev_tool), 'spend': SPEND},
              open(D2 / 'build_stats.json', 'w'), indent=1)
print(json.dumps(SPEND))
