"""T8661: how much of the base Qwen3-4B loss comes from the TEXT FORM (lower case, no punctuation, fragments)?
Same base model (pinned revision), 200 lines each, loss = next-token NLL on the text tokens (BOS prepended, no EOS).
  A  decontaminated corpus as trained (lower case, no punctuation)
  B  the same lines in the ORIGINAL corpus form (upper case, punctuation), from librispeech-lm-norm.txt
  C  ears hypotheses text from the dev-clean list (lower case, no punctuation, apostrophes kept)
"""
import gzip, json, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
REV="1cfa9a7208912126459214e8b04321603b3df60c"; TOKDIR="/work/data/hf/hub/models--Qwen--Qwen3-4B/snapshots/"+REV
tok=AutoTokenizer.from_pretrained(TOKDIR)
model=AutoModelForCausalLM.from_pretrained(TOKDIR,dtype=torch.bfloat16).to("cuda").eval()
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9\s']"," ",s.lower())).strip()
A=[json.loads(l)["text"] for _,l in zip(range(200),open("/work/data/librispeech-lm/train/jsonl_8m/lm_train_8m.jsonl"))]
# original form: find the first 200 raw lines whose normalised form matches A's normalisation key for the first raw lines
raw=[]
# original form: raw corpus lines from a fixed byte offset in the middle of the file (not the sorted prefix)
with gzip.open("/work/data/librispeech-lm/librispeech-lm-norm.txt.gz","rt") as f:
    f.seek(750_000_000); f.readline()
    for l in f:
        if len(l.split())>=6 and sum(1 for w in l.split() if w.strip(".,").lower()!="a")>=4:
            raw.append(l.rstrip("\n"))
        if len(raw)>=200: break
C=[h["text"] for r in map(json.loads,open("/work/runs/ears_nbest_distinct/dev_clean.nbest8d.jsonl")) for h in r["nbest"][:1]][:200]
@torch.inference_mode()
def loss(lines):
    tot=cnt=0.0
    for k in range(0,len(lines),8):
        enc=tok(lines[k:k+8],return_tensors="pt",padding=True,truncation=True,max_length=256)
        ids,m=enc["input_ids"].to("cuda"),enc["attention_mask"].to("cuda")
        lg=model(input_ids=ids,attention_mask=m).logits[:,:-1]
        lp=lg.log_softmax(-1).gather(-1,ids[:,1:].unsqueeze(-1)).squeeze(-1); mm=m[:,1:].float()
        tot+=float((lp*mm).sum()); cnt+=int(mm.sum())
    return -tot/cnt
for name,L in (("A corpus as trained (lower, no punct)",A),("B original corpus lines (upper, punctuated)",raw),("C ears hypothesis text, dev-clean 1-best",C)):
    print(f"{name}: loss {loss(L):.4f}  | first line: {L[0][:90]!r}", flush=True)
