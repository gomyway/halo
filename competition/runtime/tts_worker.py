"""Private Kokoro-82M worker for the T8661 stack: model, config and voice from local files, HF offline, no socket.
stdin: one JSON line {"text", "path"} per request; stdout: {"chunk": i, "samples"} per audio chunk, then
{"done": true, "samples"}; the wav goes to path."""
import json, os, sys, time
files = json.load(open(sys.argv[1]))
import numpy as np, soundfile as sf, torch
from kokoro import KModel, KPipeline
t = time.perf_counter()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = KModel(repo_id=files["repo_id"], config=files["config"], model=files["model"]).to(dev).eval()
pipe = KPipeline(lang_code="a", repo_id=files["repo_id"], model=model)
voice = files["voice"]
for _ in pipe("warming up the model.", voice=voice):
    pass
print(json.dumps({"ready": True, "device": dev, "load_s": round(time.perf_counter() - t, 2), "pid": os.getpid()}),
      flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
        chunks = []
        for i, (_gs, _ps, audio) in enumerate(pipe(req["text"], voice=voice)):
            a = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(a.astype("float32"))
            print(json.dumps({"chunk": i, "samples": int(a.size)}), flush=True)
        if not chunks:
            print(json.dumps({"error": "kokoro produced no audio"}), flush=True)
            continue
        x = np.concatenate(chunks)
        if req.get("path"):
            sf.write(req["path"], x, 24000)
        print(json.dumps({"done": True, "samples": int(x.size)}), flush=True)
    except Exception as e:  # noqa: BLE001 - reported to the stack, which fails the turn
        print(json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}), flush=True)
