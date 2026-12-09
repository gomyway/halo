"""T8661 lane C batched greedy inference (HF transformers, bf16) for base Qwen3 and LoRA checkpoints.
usage: job_infer.py --model Qwen/Qwen3-8B --rev SHA --sys SYS.txt --out DIR --suite name=path ... --cand name=path|base ...
Writes DIR/<suite>.<cand>.jsonl rows {id, kind, reply, tokens, finish}. Decoding: greedy, max_new_tokens 512,
enable_thinking=False, the same system prompt for every model."""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--model'); ap.add_argument('--rev'); ap.add_argument('--sys'); ap.add_argument('--out')
ap.add_argument('--suite', action='append', default=[]); ap.add_argument('--cand', action='append', default=[])
ap.add_argument('--batch', type=int, default=64); ap.add_argument('--max-new', type=int, default=512)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SYS = open(a.sys).read().strip()
tok = AutoTokenizer.from_pretrained(a.model, revision=a.rev)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = '<|endoftext|>'
model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.rev, dtype=torch.bfloat16, device_map='cuda').eval()
EOS = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}
suites = {}
for s in a.suite:
    n, p = s.split('=', 1)
    rows = [json.loads(l) for l in open(p)]
    suites[n] = rows[:a.limit] if a.limit else rows
cands = [c.split('=', 1) if '=' in c else (c, None) for c in a.cand]


def render(r):
    msgs = r.get('messages') or [{'role': 'user', 'content': r['prompt']}]
    return tok.apply_chat_template([{'role': 'system', 'content': SYS}] + msgs, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def run(name, rows, cand):
    texts = [render(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    res = [None] * len(rows)
    t0 = time.time(); ntok = 0
    for b in range(0, len(order), a.batch):
        idx = order[b:b + a.batch]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.no_grad():
            gen = (peft_model if peft_model is not None else model).generate(**enc, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=list(EOS))
        new = gen[:, enc['input_ids'].shape[1]:].tolist()
        for i, seq in zip(idx, new):
            n = next((k for k, t in enumerate(seq) if t in EOS), None)
            body = seq if n is None else seq[:n]
            text = tok.decode(body, skip_special_tokens=False).replace('<think>', '').replace('</think>', '').strip()
            res[i] = {'id': rows[i]['id'], 'kind': rows[i].get('kind', 'reply'), 'reply': text,
                      'tokens': len(body), 'finish': 'stop' if n is not None else 'length'}
            ntok += len(body)
    dt = time.time() - t0
    with open(os.path.join(a.out, f'{name}.{cand}.jsonl'), 'w') as f:
        for r in res:
            f.write(json.dumps(r) + '\n')
    print('LANE_C_INFER ' + json.dumps({'suite': name, 'cand': cand, 'rows': len(rows), 'secs': round(dt, 1),
                                         'gen_tokens': ntok}), flush=True)


peft_model = None
for cname, path in cands:
    if path in (None, 'base'):
        for n, rows in suites.items():
            if peft_model is None:
                run(n, rows, cname)
            else:
                with peft_model.disable_adapter():
                    run(n, rows, cname)
        continue
    from peft import PeftModel
    if peft_model is None:
        peft_model = PeftModel.from_pretrained(model, path, adapter_name=cname).eval()
    else:
        peft_model.load_adapter(path, adapter_name=cname)
    peft_model.set_adapter(cname)
    for n, rows in suites.items():
        run(n, rows, cname)
