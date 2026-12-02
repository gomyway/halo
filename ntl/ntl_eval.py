"""One-command NTL eval: balanced accuracy over the 18 labels on the fixed eval set (539-row held fold + 1,800-row
fixed train split, data/halo/ntl_eval.jsonl). Each row's prompt (same chat format as training) is run once; the 18
label strings (+ end-of-turn) are scored by summed log-prob from the cached prefix; argmax = prediction.
  python src/halo/ntl_eval.py --model Qwen/Qwen3-4B-Instruct-2507 [--adapter <dir or HF repo>] [--seed 0] [--limit N]
With --adapter it prints base (adapter disabled) and ours (adapter on). Writes per-row scores to --out (npz)."""
import argparse, json, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--adapter', default='')
ap.add_argument('--data', default='data/halo/ntl_eval.jsonl'); ap.add_argument('--labels', default='data/halo/labels.json')
ap.add_argument('--maxchars', type=int, default=2000); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--skip_base', action='store_true'); ap.add_argument('--load4', action='store_true'); ap.add_argument('--out', default='')
A = ap.parse_args(); torch.manual_seed(A.seed)
SYS = "Which AI model wrote the following passage? Answer with the model id only."
rows = [json.loads(l) for l in open(A.data)]; L = json.load(open(A.labels)); li = {l: i for i, l in enumerate(L)}
if A.limit: rows = [r for i, r in enumerate(rows) if i % max(1, len(rows) // A.limit) == 0][:A.limit]
tok = AutoTokenizer.from_pretrained(A.model)
qk = {}
if A.load4:
    from transformers import BitsAndBytesConfig
    qk = {'quantization_config': BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)}
model = AutoModelForCausalLM.from_pretrained(A.model, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa', **qk).eval()
if A.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, A.adapter).eval()
full = tok.apply_chat_template([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': 'UUU'}, {'role': 'assistant', 'content': 'LBL'}], tokenize=False)
end = full[full.index('LBL') + 3:]   # end-of-turn text after the label, as rendered in training
PRE, MID = full[:full.index('UUU')], full[full.index('UUU') + 3:full.index('LBL')]   # prompt = PRE + passage + MID (exactly the training rendering)
lab_ids = [tok(l + end, add_special_tokens=False).input_ids for l in L]; T = max(map(len, lab_ids))
lab = torch.full((18, T), tok.pad_token_id or 0, dtype=torch.long); lmask = torch.zeros(18, T)
for i, ids in enumerate(lab_ids): lab[i, :len(ids)] = torch.tensor(ids); lmask[i, :len(ids)] = 1
lab, lmask = lab.cuda(), lmask.cuda()

@torch.no_grad()
def score_all():
    S = np.zeros((len(rows), 18), dtype=np.float32)
    for k, r in enumerate(rows):
        p = tok(PRE + r['text'][:A.maxchars] + MID, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        n = p.shape[1]; out = model(input_ids=p, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values; pkv.batch_repeat_interleave(18)   # prompt cached once, shared by the 18 label continuations
        am = torch.cat([torch.ones(18, n, device='cuda'), lmask], 1).long()
        pos = torch.arange(n, n + T, device='cuda').unsqueeze(0).expand(18, -1)
        lg = model(input_ids=lab, attention_mask=am, past_key_values=pkv, position_ids=pos).logits.float()
        logits = torch.cat([out.logits[:, -1:].float().expand(18, -1, -1), lg[:, :-1]], 1)
        lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        S[k] = (lp * lmask).sum(1).cpu().numpy()
        if k % 200 == 0: print(f'  row {k}/{len(rows)}', flush=True)
    return S

def bacc(S, y):
    p = S.argmax(1); return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))

y = np.array([li[r['model']] for r in rows]); sp = np.array([r['split'] for r in rows]); res = {}
runs = ([] if (A.skip_base and A.adapter) else ['base']) + (['ours'] if A.adapter else [])
for tag in runs:
    t0 = time.time()
    if A.adapter:
        (model.disable_adapter_layers if tag == 'base' else model.enable_adapter_layers)()
    S = score_all(); r_ = {'all': bacc(S, y)}
    for s in np.unique(sp): r_[s] = bacc(S[sp == s], y[sp == s])
    r_['n'] = len(rows); r_['sec'] = round(time.time() - t0); res[tag] = r_
    if A.out: np.savez(A.out + f'.{tag}.npz', scores=S, logits=S, y=y, split=sp, ids=np.array([str(r['id']) for r in rows]), labels=np.array(L))
    print(f"{tag}: balanced accuracy (18 labels) all={r_['all']:.4f} " + ' '.join(f'{s}={r_[s]:.4f}' for s in np.unique(sp)) + f" n={len(rows)}", flush=True)
print(json.dumps({'model': A.model, 'adapter': A.adapter, 'seed': A.seed, **res}))
