"""Full-stack CUDA turn bench on one GPU: ears -> brain (streamed) -> TTS (Kokoro-82M, first sentence).
Per turn: ears RTF, brain TTFT, time to first sentence, TTS time to first audio, end-to-end latency (end of user
audio -> first TTS audio sample ready), peak VRAM. Turns = first N VoiceBench commoneval prompts (real speakers),
2 warm-up turns excluded. Run offline (HF_HUB_OFFLINE=1) under `strace -f -e trace=connect` for the network audit.
Usage: python stack_bench.py --brain Qwen/Qwen3-4B --rev <sha> [--quant none|int8|nf4] [--turns 20] --out <json>
       [--ears turbo]   (VoiceEdge ears plug in here once its head checkpoint is available)
"""

import argparse
import io
import json
import re
import statistics
import threading
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import (AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, WhisperForConditionalGeneration,
                          WhisperProcessor)

W = "/data/workstreams/T8661/work"
SYS = ("You are a helpful voice assistant. The user's words come from speech recognition and may contain errors; "
       "your reply will be spoken aloud, so answer in plain conversational sentences without markdown, lists or "
       "emojis, and keep it short unless asked for detail.")


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", required=True); ap.add_argument("--rev", default=None)
    ap.add_argument("--quant", default="none"); ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--out", required=True); ap.add_argument("--max_new", type=int, default=200)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    wp = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo",
                                          revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9")
    wm = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3-turbo", revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    kw = dict(revision=a.rev, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev)
    if a.quant != "none":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if a.quant == "int8" else
                                     BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.bfloat16))
    tok = AutoTokenizer.from_pretrained(a.brain, revision=a.rev)
    lm = AutoModelForCausalLM.from_pretrained(a.brain, **kw).eval()
    from kokoro import KPipeline
    tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=dev)

    rows = pq.read_table(f"{W}/data/voicebench/commoneval.0.parquet").slice(0, a.turns + 2).to_pylist()
    turns = []
    torch.cuda.reset_peak_memory_stats()
    for i, r in enumerate(rows):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            g = np.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        dur = len(x) / 16000
        t0 = sync()  # end of user audio (whole utterance available; no streaming ears)
        f = wp(x, sampling_rate=16000, return_tensors="pt").input_features.to(dev, torch.bfloat16)
        with torch.inference_mode():
            heard = wp.batch_decode(wm.generate(f, language="en", task="transcribe"), skip_special_tokens=True)[0]
        t_ears = sync() - t0
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": f"[emotion=unknown] {heard.strip()}"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
                                      return_dict=True)["input_ids"].to(dev)
        st = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        th = threading.Thread(target=lambda: lm.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                                         streamer=st))
        tb = sync(); th.start()
        text, t_first_tok, t_sent = "", None, None
        for piece in st:
            if t_first_tok is None and piece:
                t_first_tok = time.perf_counter() - tb
            text += piece
            if t_sent is None and re.search(r"[.!?](\s|$)", text.replace("<think>", "").replace("</think>", "")):
                t_sent = time.perf_counter() - tb
                break
        first_sentence = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if t_sent is None:
            t_sent = time.perf_counter() - tb
        ts = sync()
        audio0 = next(iter(tts(first_sentence or "Okay.", voice="af_heart")))[2]
        t_tts = sync() - ts
        e2e = sync() - t0
        rest = "".join(st)  # drain the generator so the thread ends
        th.join()
        if i >= 2:
            turns.append({"turn": i - 1, "audio_s": round(dur, 2), "ears_s": round(t_ears, 4),
                          "ears_rtf": round(t_ears / dur, 4), "brain_ttft_s": round(t_first_tok or 0, 4),
                          "brain_first_sentence_s": round(t_sent, 4), "tts_first_audio_s": round(t_tts, 4),
                          "e2e_s": round(e2e, 4), "heard": heard.strip(), "reply": (text + rest).strip()[:400],
                          "tts_samples": int(audio0.shape[0])})
            print(json.dumps(turns[-1]), flush=True)
    e = sorted(t["e2e_s"] for t in turns)
    summ = {"brain": a.brain, "quant": a.quant, "n": len(turns), "gpu": torch.cuda.get_device_name(),
            "p50_e2e_s": statistics.median(e), "p95_e2e_s": e[min(len(e) - 1, int(round(0.95 * (len(e) - 1))))],
            "p50_brain_ttft_s": statistics.median(t["brain_ttft_s"] for t in turns),
            "p50_tts_first_audio_s": statistics.median(t["tts_first_audio_s"] for t in turns),
            "mean_ears_rtf": statistics.mean(t["ears_rtf"] for t in turns),
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
    print(json.dumps(summ))
    json.dump({"summary": summ, "turns": turns}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
