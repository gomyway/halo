"""T8661 ears baseline: decode a manifest into genuine n-best lists with the frozen VoiceEdge ears.

Path (all frozen, nothing is trained here):
  audio 16 kHz mono -> whisper-style log-mel (n_fft 400, hop 160, 128 bins, mel_filters.npz)
  -> MOSS Stage-2 audio encoder (ext/leo_stt/audio_encoder.safetensors, bf16, eval)
  -> STT head TransformerHead(640, 10, 10, 5000) (ext/leo_stt/runs/swa_iter3way/best_model.pt)
  -> pyctcdecode beam search with KenLM 3-gram (alpha 0.1, beta 3.0), the VoiceEdge recipe.
Emotion: the VoiceEdge MLP head on the mean-pooled encoder frame embedding (4 classes).

Per utterance we keep up to --nbest hypotheses, each with its raw CTC log-prob (`ctc`, the
decoder's `logit_score`), its KenLM score (`lm`, the decoder's `lm_score`) and its rank in the
beam. `text` is the hypothesis as the ears emit it, normalised with the VoiceEdge normalizer
(pipeline/40_eval normalize: lower case, [^a-z0-9\\s'] -> space). `ref` is the reference
normalised the same way. This is the same normalisation VoiceEdge's dump_nbest.py applies.

`ears_1best` is the top of the beam (highest ctc + 0.1*lm, i.e. what the ears ship as their
transcript). It is stored separately so a consumer never has to re-derive the decode order.

Usage:
  python scripts/ears_nbest.py --manifest data/evals/v1/rescore_test_clean.jsonl \
      --out runs/ears_nbest/test_clean.nbest8.jsonl --nbest 8 [--limit N] [--name test_clean]
Manifest rows: {"id", "ref", "src": <parquet>, "row": <int>} (LibriSpeech parquet audio bytes)
            or {"id", "ref", "audio": <flac/wav path>} (real-world slice).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
from pyctcdecode import build_ctcdecoder
from safetensors.torch import load_file
from scipy.signal import resample_poly
from tokenizers import Tokenizer

W = Path(__import__("os").environ.get("T8661_ASSETS", "/data/workstreams/T8661/work"))
EARS = W / "ext" / "leo_stt"
EMO = W / "ext" / "voiceedge_emotion"
sys.path.insert(0, str(EARS))
from src.modeling_moss_audio import MossAudioEncoder  # noqa: E402
from src.configuration_moss_audio import MossAudioEncoderConfig  # noqa: E402
import transformers.models.whisper.modeling_whisper as _mw  # noqa: E402


class _LayerTupleReturn(_mw.WhisperEncoderLayer):
    """API shim only, no modelling change.

    ext/leo_stt/src/modeling_moss_audio.py reads a Whisper encoder layer as
    ``layer(x, attention_mask, layer_head_mask=None, output_attentions=False)[0]``
    (the transformers 4.x contract: the layer returns a tuple). In transformers
    5.x ``WhisperEncoderLayer.forward`` returns a bare tensor, so ``[0]`` would
    take the first batch element and every later layer would see a wrong layout.
    This subclass restores the tuple return so the frozen upstream code runs as
    written. The weights, the math and the layer's own forward are unchanged.
    """

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        return (out,) if torch.is_tensor(out) else out

CKPT = EARS / "runs" / "swa_iter3way" / "best_model.pt"
ENC = EARS / "audio_encoder.safetensors"
MEL = EARS / "mel_filters.npz"
LM = EARS / "lm" / "lm.arpa"
BPE = EARS / "bpe_tokenizer.json"
D, N, H, VOCAB = 640, 10, 10, 5000
ALPHA, BETA = 0.1, 3.0  # VoiceEdge's tuned KenLM weights (pipeline/40_eval)
EMO_LABELS = ["anxious", "excited", "neutral", "sad"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ve_norm(s: str) -> str:
    """VoiceEdge normalizer (pipeline/40_eval/e2e_asr_eval.py)."""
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


class TransformerHead(nn.Module):
    """VoiceEdge STT head: proj 1280->d, learned positions, N pre-norm transformer layers, vocab."""

    def __init__(self, d, n, h, vocab, max_T=2200):
        super().__init__()
        self.proj = nn.Linear(1280, d)
        self.pos = nn.Parameter(torch.zeros(1, max_T, d))
        layer = nn.TransformerEncoderLayer(d, h, d * 4, dropout=0.0, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.tr = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        x = self.proj(x) + self.pos[:, : x.size(1)]
        return self.head(self.ln(self.tr(x)))


def load_audio(rec, cache):
    if "audio" in rec:
        x, sr = sf.read(str(W / rec["audio"]), dtype="float32", always_2d=True)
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
    return np.ascontiguousarray(x, dtype=np.float32)


class Ears:
    def __init__(self, device="cuda"):
        self.device = device
        ac = json.load(open(EARS / "config.json"))["audio_config"]
        enc_cfg = MossAudioEncoderConfig(**{k: v for k, v in ac.items() if k != "_attn_implementation"})
        self.enc = MossAudioEncoder(enc_cfg).to(device).to(torch.bfloat16).eval()
        sd = load_file(str(ENC))
        sd = {k[len("audio_encoder."):] if k.startswith("audio_encoder.") else k: v for k, v in sd.items()}
        missing, unexpected = self.enc.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        for p in self.enc.parameters():
            p.requires_grad_(False)
        # Swap each layer's class for the tuple-returning shim (same object, same parameters,
        # same state_dict keys) so the upstream MossAudioEncoder forward is used unchanged.
        for layer in self.enc.layers:
            layer.__class__ = _LayerTupleReturn

        self.stt = TransformerHead(D, N, H, VOCAB).to(device).eval()
        self.stt.load_state_dict(torch.load(str(CKPT), map_location=device, weights_only=True), strict=True)
        for p in self.stt.parameters():
            p.requires_grad_(False)

        fb = np.load(MEL)
        keys = [k for k in fb.files if fb[k].shape[0] == 128 or fb[k].shape[1] == 128]
        mat = fb[keys[0]] if keys else fb[fb.files[0]]
        if mat.shape[0] != 128:
            mat = mat.T
        assert mat.shape[0] == 128, mat.shape
        self.mel_filters = torch.from_numpy(mat.astype(np.float32)).to(device)
        self.hann = torch.hann_window(400).to(device)

        tok = Tokenizer.from_file(str(BPE))
        assert tok.get_vocab_size() == VOCAB, tok.get_vocab_size()
        labels = []
        for i in range(VOCAB):
            t = tok.id_to_token(i)
            if i == 0 or t == "<blank>":
                labels.append("")
            elif t.startswith("<") and t.endswith(">"):
                labels.append(f"⌬{i}⌬")
            else:
                t2 = t.replace("Ġ", "▁").replace("Ċ", "").replace(" ", "")
                labels.append(t2 if t2 else f"⌬{i}⌬")
        self.decoder = build_ctcdecoder(labels, kenlm_model_path=str(LM), alpha=ALPHA, beta=BETA)

        emo = load_file(str(EMO / "mlp_weights.safetensors"))
        self.emo = {k: v.to(device) for k, v in emo.items()}

    @torch.no_grad()
    def log_mel(self, audio: np.ndarray) -> torch.Tensor:
        a = torch.from_numpy(audio).to(self.device)
        stft = torch.stft(a, n_fft=400, hop_length=160, window=self.hann, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = self.mel_filters @ mag
        logspec = torch.clamp(mel, min=1e-10).log10()
        logspec = torch.maximum(logspec, logspec.max() - 8.0)
        logspec = (logspec + 4.0) / 4.0
        return logspec

    @torch.no_grad()
    def frames(self, audio: np.ndarray) -> torch.Tensor:
        """Frozen encoder output, float32, shape (T_frames, 1280)."""
        mel = self.log_mel(audio).to(torch.bfloat16)
        out = self.enc(mel, output_deepstack_hidden_states=False)
        return out.last_hidden_state.squeeze(0).float()

    @torch.no_grad()
    def emotion(self, frames: torch.Tensor) -> dict:
        e = self.emo
        pooled = frames.mean(dim=0)
        z = (pooled - e["input_mean"]) / e["input_std"]
        h1 = torch.relu(e["fc1.weight"] @ z + e["fc1.bias"])
        h2 = torch.relu(e["fc2.weight"] @ h1 + e["fc2.bias"])
        logits = e["fc3.weight"] @ h2 + e["fc3.bias"]
        p = torch.softmax(logits.float(), -1).tolist()
        return {"emotion": EMO_LABELS[int(np.argmax(p))], "emotion_probs": {k: round(v, 4) for k, v in zip(EMO_LABELS, p)}}

    @torch.no_grad()
    def nbest(self, frames: torch.Tensor, nbest: int, beam_width: int = 200, distinct: bool = False):
        logits = self.stt(frames[None])[0, : frames.size(0)]
        logp = logits.log_softmax(-1).cpu().numpy().astype(np.float32)
        beams = self.decoder.decode_beams(logp, beam_width=beam_width)
        out, seen = [], set()
        for rank, b in enumerate(beams):
            t = ve_norm(b[0])
            if not t or (distinct and t in seen):
                continue
            seen.add(t)
            out.append({"rank": rank, "text": t, "ctc": float(b[3]), "lm": float(b[4])})
            if len(out) >= nbest:
                break
        return out, len(beams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nbest", type=int, default=8)
    ap.add_argument("--beam-width", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=None, help="split name recorded in each record")
    ap.add_argument("--distinct", action="store_true",
                    help="keep only the first beam of each distinct normalised text and continue down the beam "
                         "until --nbest distinct hypotheses are collected (the 1-best is unchanged)")
    a = ap.parse_args()
    out_path = W / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ears = Ears()
    print(f"[load] encoder+STT+KenLM+emotion in {time.perf_counter() - t0:.1f}s", flush=True)

    recs = [json.loads(l) for l in open(W / a.manifest)]
    if a.limit:
        recs = recs[: a.limit]
    name = a.name or Path(a.manifest).stem
    cache: dict = {}
    refs, hyps1 = [], []
    audio_s = 0.0
    t1 = time.perf_counter()
    with open(out_path, "w") as fo:
        for i, rec in enumerate(recs):
            audio = load_audio(rec, cache)
            audio_s += audio.size / 16000
            fr = ears.frames(audio)
            hyps, n_beams = ears.nbest(fr, a.nbest, a.beam_width, a.distinct)
            emo = ears.emotion(fr)
            ref = ve_norm(rec["ref"])
            r = {"id": rec["id"], "split": name, "ref": ref, "ears_1best": hyps[0]["text"] if hyps else "",
                 "n_beams_total": n_beams, "n_hyps": len(hyps), "nbest": hyps, "dur": round(audio.size / 16000, 3)}
            r.update(emo)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            refs.append(ref)
            hyps1.append(r["ears_1best"])
            if (i + 1) % 100 == 0 or i + 1 == len(recs):
                el = time.perf_counter() - t1
                print(f"  {i + 1}/{len(recs)}  wer_1best={wer(refs, hyps1):.4f}  "
                      f"{(i + 1) / el:.1f} utt/s  rtf={el / max(audio_s, 1e-9):.4f}", flush=True)
    el = time.perf_counter() - t1
    summ = {"name": name, "manifest": a.manifest, "n": len(recs), "nbest": a.nbest, "beam_width": a.beam_width, "distinct": a.distinct,
            "wer_1best": wer(refs, hyps1), "audio_s": round(audio_s, 1), "decode_s": round(el, 1),
            "rtf": round(el / max(audio_s, 1e-9), 5),
            "hashes": {k: sha256(p) for k, p in {"stt_ckpt": CKPT, "audio_encoder": ENC, "mel_filters": MEL,
                                                  "lm_arpa": LM, "bpe_tokenizer": BPE,
                                                  "emotion_mlp": EMO / "mlp_weights.safetensors"}.items()}}
    with open(str(out_path) + ".summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    print("[summary] " + json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
