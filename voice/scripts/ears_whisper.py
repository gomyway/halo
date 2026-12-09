"""Ears benchmark / n-best dump with whisper-large-v3-turbo (MIT), matched to VoiceEdge's scoring: WER with both
VoiceEdge normalize() (pipeline/40_eval/e2e_asr_eval.py) and whisper EnglishTextNormalizer (eval_whisper_normalizer.py),
corpus-level edit distance. RTF = wall decode time / audio seconds, batch 1, bf16, sdpa, on the GPU it runs on.
Usage (in the Halo image): python ears_whisper.py --manifest data/evals/v1/rescore_test_clean.jsonl --out <jsonl>
       [--nbest 8] [--limit N]   (paths relative to the work dir, /work in the container)
"""

import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

W = Path("/work")
MID = "openai/whisper-large-v3-turbo"
REV = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def ve_norm(s):
    s = s.lower()
    s = re.sub(r"<thinking>.*?</thinking>", " ", s, flags=re.DOTALL)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(refs, hyps):
    d = n = 0
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        prev = list(range(len(hw) + 1))
        for i, a in enumerate(rw, 1):
            cur = [i]
            for j, b in enumerate(hw, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
            prev = cur
        d += prev[-1]
        n += max(len(rw), 1)
    return d / max(n, 1)


def load_audio(rec, cache):
    if "audio" in rec:
        x, sr = sf.read(W / rec["audio"], dtype="float32", always_2d=True)
    else:
        if rec["src"] not in cache:
            cache.clear()
            cache[rec["src"]] = pq.read_table(W / rec["src"], columns=["audio"]).column("audio")
        a = cache[rec["src"]][rec["row"]].as_py()
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nbest", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    proc = WhisperProcessor.from_pretrained(MID, revision=REV)
    model = WhisperForConditionalGeneration.from_pretrained(MID, revision=REV, torch_dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").cuda().eval()
    en_norm = proc.tokenizer.normalize  # whisper EnglishTextNormalizer
    recs = [r for r in map(json.loads, open(W / a.manifest)) if "audio" in r or "src" in r]  # skip text-only tool turns
    if a.limit:
        recs = recs[: a.limit]
    cache, out = {}, []
    t_audio = t_greedy = t_beam = 0.0
    with torch.inference_mode():
        for i, r in enumerate(recs):
            x = load_audio(r, cache)
            feats = proc(x, sampling_rate=16000, return_tensors="pt").input_features.cuda().to(torch.bfloat16)
            kw = dict(language="en", task="transcribe")
            torch.cuda.synchronize(); t0 = time.perf_counter()
            g = model.generate(feats, num_beams=1, do_sample=False, **kw)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            b = model.generate(feats, num_beams=a.nbest, num_return_sequences=a.nbest, do_sample=False,
                               output_scores=True, return_dict_in_generate=True, **kw)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            t_audio += len(x) / 16000; t_greedy += t1 - t0; t_beam += t2 - t1
            texts = proc.batch_decode(b.sequences, skip_special_tokens=True)
            scores = b.sequences_scores.float().cpu().tolist()
            out.append({"id": r["id"], "ref": r.get("ref", r.get("prompt")), "greedy": proc.batch_decode(
                g, skip_special_tokens=True)[0].strip(), "nbest": [{"text": t.strip(), "score": s}
                                                                  for t, s in zip(texts, scores)],
                        "dur": round(len(x) / 16000, 3), "emotion": None})
            if (i + 1) % 200 == 0:
                print(i + 1, f"rtf_greedy={t_greedy / t_audio:.4f}", flush=True)
    with open(W / a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    summ = {"manifest": a.manifest, "n": len(out), "audio_s": round(t_audio, 1),
            "rtf_greedy": t_greedy / t_audio, "rtf_beam": t_beam / t_audio, "gpu": torch.cuda.get_device_name()}
    if out[0]["ref"] is not None and "rescore" in a.manifest:
        refs = [o["ref"] for o in out]
        for k, f in [("ve", ve_norm), ("whisper", en_norm)]:
            summ[f"wer_greedy_{k}"] = wer([f(x) for x in refs], [f(o["greedy"]) for o in out])
            summ[f"wer_beam1_{k}"] = wer([f(x) for x in refs], [f(o["nbest"][0]["text"]) for o in out])
            summ[f"wer_oracle_{k}"] = wer([f(x) for x in refs], [min((f(h["text"]) for h in o["nbest"]),
                                          key=lambda h, rr=f(o["ref"]): wer([rr], [h])) for o in out])
    print(json.dumps(summ))
    with open(W / (a.out + ".summary.json"), "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
