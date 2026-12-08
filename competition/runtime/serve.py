"""Start the T8661 voice stack exactly as cuda-run-r15-a ran it: VoiceEdge ears -> LM8 v2
rescorer -> Halo brain
(two LoRA adapters on one nf4 Qwen/Qwen3-8B) -> a private Kokoro-82M child, API on 127.0.0.1 only.
stack_defaults.json carries r15-a's settings; T8661_ASSETS holds the weights.
--check (install time, online): verify every input, stage any missing pinned Kokoro file at its revision, check the
Kokoro sha256s, and write the offline config the TTS probe and the server use. Without --check: run the server offline;
the Kokoro child's stderr is relayed into this process's stderr (the server log) as well as tts_worker.log, and its
stdout stays the private JSON protocol."""
import hashlib, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_REV = "f3ff3571791e39611d31c381e3a41a3af07b4987"
KOKORO_SHA = {"config.json": "5abb01e2403b072b", "kokoro-v1_0.pth": "496dba118d1a58f5",
              "voices/af_heart.pt": "0ab5709b8ffab19b"}
assets = Path(os.environ.get("T8661_ASSETS", str(HERE / "assets")))
prefix = Path(os.environ.get("T8661_RUNTIME_PREFIX", str(HERE / ".runtime")))
state = Path(os.environ.get("T8661_STATE", str(prefix / "state")))
port = int(os.environ.get("T8661_PORT", "8765"))
kokoro = Path(os.environ.get("T8661_KOKORO", str(Path.home() / ".cache/huggingface/hub/models--hexgrad--Kokoro-82M"
                                                  f"/snapshots/{KOKORO_REV}")))
d = json.load(open(HERE / "stack_defaults.json"))
cfg = dict(d["fixed"])
cfg.update({k: str(assets / rel) for k, rel in d["assets"].items()})
files = {"repo_id": KOKORO_REPO, "config": str(kokoro / "config.json"), "model": str(kokoro / "kokoro-v1_0.pth"),
         "voice": str(kokoro / "voices/af_heart.pt")}
# the offline environment of the TTS child and DNSMOS: explicit, nothing inherited but the basics
tts_env = {k: os.environ[k] for k in ("HOME", "USER", "LANG", "CUDA_VISIBLE_DEVICES") if k in os.environ}
tts_env.update(PATH="/usr/local/bin:/usr/bin:/bin", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO",
               HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               PYTHONUNBUFFERED="1", HF_HOME=os.environ.get("T8661_HF_HOME", str(assets / "data/hf")))


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


if "--check" in sys.argv:
    staged = []
    for rel in KOKORO_SHA:
        if not (kokoro / rel).exists():
            from huggingface_hub import hf_hub_download
            got = Path(hf_hub_download(KOKORO_REPO, rel, revision=KOKORO_REV))
            staged.append(rel)
            if got.resolve() != (kokoro / rel).resolve() and not (kokoro / rel).exists():
                print(json.dumps({"ok": False, "staged_elsewhere": str(got)}), flush=True)
                sys.exit(2)
    sums = {rel: sha16(kokoro / rel) for rel in KOKORO_SHA}
    bad = {rel: s for rel, s in sums.items() if s != KOKORO_SHA[rel]}
    venvs = ("tts",) if os.environ.get("T8661_NATIVE_PROBE") == "1" else ("voice", "tts", "mos")
    need = [cfg[k] for k in d["assets"]] + [str(assets / rel) for rel in d["ears_files"]] + [
        str(prefix / v / "bin/python") for v in venvs]
    missing = [p for p in need if not Path(p).exists()]
    if missing or bad:
        print(json.dumps({"ok": False, "missing": missing, "kokoro_sha_mismatch": bad}), flush=True)
        sys.exit(2)
    # espeak-ng keeps its data path in a 160-byte buffer: a longer path (a deep fresh clone) is dropped at
    # espeak_Initialize and the library falls back to the wheel builder's compiled path. espeak then reads
    # ESPEAK_DATA_PATH, so give it a short link to this tts venv's own espeak-ng-data.
    data = subprocess.check_output([str(prefix / "tts/bin/python"), "-c",
                                    "import espeakng_loader; print(espeakng_loader.get_data_path())"],
                                   text=True).strip()
    esp = Path(os.environ.get("T8661_ESPEAK_HOME") or Path.home() / ".cache/t8661-espeak" /
               hashlib.sha256(str(prefix).encode()).hexdigest()[:8])
    esp.mkdir(parents=True, exist_ok=True)
    link = esp / "espeak-ng-data"
    if link.is_symlink() and os.readlink(link) != data:
        link.unlink()
    if not link.exists():
        link.symlink_to(data)
    if len(str(link)) > 150 or not (link / "phontab").is_file():
        print(json.dumps({"ok": False, "espeak_link": str(link), "espeak_data": data}), flush=True)
        sys.exit(2)
    tts_env["ESPEAK_DATA_PATH"] = str(esp)
    state.mkdir(parents=True, exist_ok=True)
    (state / "turn_audio").mkdir(exist_ok=True)
    (state / "tts_files.json").write_text(json.dumps(files))
    (state / "tts_env.json").write_text(json.dumps(tts_env))
    print(json.dumps({"ok": True, "assets": str(assets), "inputs": len(need) + 3, "kokoro_rev": KOKORO_REV,
                      "kokoro_sha16": sums, "kokoro_staged": staged, "espeak_data_path": str(esp),
                      "espeak_wheel_data": data}), flush=True)
    sys.exit(0)

# a stack never starts on files the check did not write
tts_env = json.loads((state / "tts_env.json").read_text())
env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
           TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           T8661_ASSETS=str(assets), HF_HOME=tts_env["HF_HOME"], PYTHONUNBUFFERED="1")
cfg.update({"ears_script": str(HERE / "ears_nbest.py"), "pylib": str(state), "port": port, "folder": str(state),
            "audio_dir": str(state / "turn_audio"), "tts_python": str(prefix / "tts/bin/python"),
            "tts_worker": str(HERE / "tts_worker.py"), "tts_files": str(state / "tts_files.json"), "tts_env": tts_env,
            "mos_python": str(prefix / "mos/bin/python"), "mos_script": str(HERE / "dnsmos.py")})
(state / "stack_config.json").write_text(json.dumps(cfg, indent=1))
RELAY = """import runpy, subprocess, sys, threading
_Popen = subprocess.Popen
class _Relay(_Popen):
    def __init__(self, args, *a, **kw):
        tts = isinstance(args, (list, tuple)) and len(args) > 1 and str(args[1]).endswith("tts_worker.py")
        sink = kw.get("stderr") if tts else None
        if tts:
            kw["stderr"] = subprocess.PIPE
        super().__init__(args, *a, **kw)
        if tts:
            def pump(src=self.stderr, sink=sink):
                for line in iter(src.readline, ""):
                    line = line if isinstance(line, str) else line.decode(errors="replace")
                    sys.stderr.write("[tts-worker] " + line); sys.stderr.flush()
                    try:
                        sink.write(line.encode()); sink.flush()
                    except Exception:
                        pass
            threading.Thread(target=pump, daemon=True).start()
subprocess.Popen = _Relay
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
py = str(prefix / "voice/bin/python")
os.chdir(state)
os.execve(py, [py, "-c", RELAY, str(HERE / "stack_server.py"), str(state / "stack_config.json")], env)
