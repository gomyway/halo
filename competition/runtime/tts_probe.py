"""Install-time proof of the private Kokoro worker: this interpreter (the stack's tts venv)
runs tts_worker.py as a child with the stack's offline env and its private stdin/stdout JSON protocol, to ready
and done, and the
wav must decode
with samples. It also synthesizes the dev-only spoken prompts the smoke and session turns use (never held-out audio).
Writes <state>/tts_probe.json; exit 0 only on a pass. With --info it only prints this interpreter's relevant imports."""
import importlib.metadata as md, json, os, subprocess, sys, threading, time
from pathlib import Path

PROMPTS = ["What is a good way to start the morning?", "Can you remind me to call my sister tomorrow?",
           "Tell me one short fact about the moon.", "How long should I boil an egg?"]


def info():
    out = {"executable": sys.executable, "python": sys.version.split()[0]}
    for dist in ("kokoro", "misaki", "torch", "spacy", "en-core-web-sm", "espeakng-loader", "numpy", "soundfile",
                 "huggingface-hub", "transformers", "phonemizer-fork"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    try:
        import kokoro, misaki
        out["kokoro_file"], out["misaki_file"] = kokoro.__file__, misaki.__file__
    except Exception as e:  # noqa: BLE001 - recorded
        out["import_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        import espeakng_loader
        out["espeak_lib"], out["espeak_data"] = espeakng_loader.get_library_path(), espeakng_loader.get_data_path()
    except Exception as e:  # noqa: BLE001 - recorded
        out["espeak_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        import torch
        out["torch_cuda"], out["cuda_ok"] = torch.version.cuda, torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001 - recorded
        out["torch_error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def espeak_native():
    """The worker's own native path: misaki.espeak configures the phonemizer wrapper (library + data path), then
    the backend runs espeak_Initialize. Records what espeak actually opened and a real phonemization."""
    import hashlib
    out = {"ESPEAK_DATA_PATH": os.environ.get("ESPEAK_DATA_PATH")}

    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    try:
        import espeakng_loader
        import misaki.espeak  # noqa: F401 - its import sets EspeakWrapper library and data path, as in the worker
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        out["wheel_lib"], out["wheel_data"] = espeakng_loader.get_library_path(), espeakng_loader.get_data_path()
        out["wrapper_data_path_set"] = EspeakWrapper._ESPEAK_DATA_PATH
        backend = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
        out["phonemized"] = backend.phonemize(["Tell me one short fact about the moon."])
        out["espeak_version"] = ".".join(map(str, EspeakWrapper().version))
        opened = EspeakWrapper().data_path
        out["data_opened"] = str(opened)
        out["phontab"] = os.path.realpath(os.path.join(str(opened), "phontab"))
        out["phontab_sha256"] = sha(out["phontab"])
        out["lib_sha256"] = sha(out["wheel_lib"])
        out["lib_mapped"] = sorted({x.split()[-1] for x in open("/proc/self/maps") if "libespeak-ng" in x})
        out["ok"] = bool(out["phonemized"] and out["phonemized"][0].strip()) and os.path.isfile(out["phontab"])
    except Exception as e:  # noqa: BLE001 - recorded, the probe fails on it
        out["error"], out["ok"] = f"{type(e).__name__}: {e}"[:400], False
    return out


if sys.argv[1:2] == ["--info"]:
    print(json.dumps(info()))
    sys.exit(0)
if sys.argv[1:2] == ["--espeak"]:
    print(json.dumps(espeak_native()))
    sys.exit(0)
state = Path(sys.argv[1])
here = Path(__file__).resolve().parent
env = json.loads((state / "tts_env.json").read_text())
clips = state / "dev_clips"
clips.mkdir(exist_ok=True)
rec = {"at": time.time(), "interpreter": info(), "env_keys": sorted(env),
       "offline": {k: env.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME")}}
err_path = state / "tts_probe_stderr.log"
# the native espeak initialization, in a child with the worker's exact env and interpreter, before the worker
nat = subprocess.run([sys.executable, __file__, "--espeak"], env=env, cwd=str(state), capture_output=True, text=True,
                     timeout=300)
try:
    rec["espeak"] = json.loads(nat.stdout.strip().splitlines()[-1])
except (ValueError, IndexError):
    rec["espeak"] = {"ok": False, "exit": nat.returncode}
rec["espeak"]["stderr_tail"] = (nat.stderr or "")[-800:]
t0 = time.time()
p = subprocess.Popen([sys.executable, str(here / "tts_worker.py"), str(state / "tts_files.json")],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(err_path, "ab"), env=env,
                     cwd=str(state), text=True, bufsize=1)
lines = []
threading.Thread(target=lambda: [lines.append(x) for x in p.stdout] and None, daemon=True).start()


def next_event(timeout):
    end = time.time() + timeout
    while time.time() < end:
        if lines:
            raw = lines.pop(0)
            try:
                return json.loads(raw)
            except ValueError:
                rec.setdefault("stdout_noise", []).append(raw[:200])
                continue
        if p.poll() is not None and not lines:
            time.sleep(0.5)
            if not lines:
                return {"eof": True, "exit": p.returncode}
        time.sleep(0.05)
    return {"timeout": timeout}


ok = False
try:
    ready = next_event(300)
    rec["ready"], rec["ready_s"] = ready, round(time.time() - t0, 2)
    if ready.get("ready"):
        import soundfile as sf
        done_all = []
        for i, text in enumerate(PROMPTS):
            path = clips / f"dev_{i}.wav"
            p.stdin.write(json.dumps({"text": text, "path": str(path)}) + "\n"); p.stdin.flush()
            while True:
                ev = next_event(120)
                if "chunk" not in ev:
                    break
            x, sr = sf.read(str(path)) if path.exists() else ([], 0)
            done_all.append({"text": text, "done": ev, "sr": sr, "samples": len(x), "wav": str(path)})
            if not (ev.get("done") and len(x) > 0):
                break
        rec["synth"] = done_all
        ok = (len(done_all) == len(PROMPTS) and all(r["done"].get("done") and r["samples"] > 0 for r in done_all)
              and rec["espeak"].get("ok") is True)
finally:
    try:
        p.stdin.close()
        p.wait(30)
    except Exception:  # noqa: BLE001
        p.kill()
    rec["worker_exit"] = p.returncode
    rec["elapsed_s"] = round(time.time() - t0, 2)
    rec["stderr_tail"] = err_path.read_text(errors="replace")[-2500:] if err_path.exists() else ""
    rec["ok"] = ok
    (state / "tts_probe.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec.get(k) for k in ("ok", "ready", "ready_s", "worker_exit", "elapsed_s")}), flush=True)
    if not ok:
        sys.stderr.write(rec["stderr_tail"][-1500:] + "\n")
sys.exit(0 if ok else 4)
