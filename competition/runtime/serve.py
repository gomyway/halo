"""Start the T8661 voice stack exactly as cuda-run-r15-a ran it: VoiceEdge ears -> LM8 v2 rescorer
-> Halo brain(two LoRA adapters on one nf4 Qwen/Qwen3-8B) -> a private Kokoro-82M child, API on 127.0.0.1 only.
stack_defaults.json carries r15-a's settings; T8661_ASSETS is the directory holding the weights.
--check validates the inputs and exits (used by install_and_serve.sh)."""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROXY = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "ftp_proxy",
         "FTP_PROXY", "no_proxy", "NO_PROXY")
assets = Path(os.environ.get("T8661_ASSETS", "/data/workstreams/T8661/work"))
prefix = Path(os.environ.get("T8661_RUNTIME_PREFIX", str(HERE / ".runtime")))
state = Path(os.environ.get("T8661_STATE", str(prefix / "state")))
port = int(os.environ.get("T8661_PORT", "8765"))
kokoro = Path(os.environ.get("T8661_KOKORO", str(Path.home() / ".cache/huggingface/hub/models--hexgrad--Kokoro-82M"
                                                  "/snapshots/f3ff3571791e39611d31c381e3a41a3af07b4987")))
d = json.load(open(HERE / "stack_defaults.json"))
cfg = dict(d["fixed"])
cfg.update({k: str(assets / rel) for k, rel in d["assets"].items()})
files = {"repo_id": "hexgrad/Kokoro-82M", "config": str(kokoro / "config.json"),
         "model": str(kokoro / "kokoro-v1_0.pth"), "voice": str(kokoro / "voices/af_heart.pt")}
need = [cfg[k] for k in d["assets"]] + [files[k] for k in ("config", "model", "voice")] + [
    str(assets / rel) for rel in d["ears_files"]] + [str(prefix / v / "bin/python") for v in ("voice", "tts", "mos")]
missing = [p for p in need if not Path(p).exists()]
if missing:
    print(json.dumps({"ok": False, "missing": missing}), flush=True)
    sys.exit(2)
if "--check" in sys.argv:
    print(json.dumps({"ok": True, "assets": str(assets), "inputs": len(need)}), flush=True)
    sys.exit(0)
state.mkdir(parents=True, exist_ok=True)
(state / "turn_audio").mkdir(exist_ok=True)
(state / "tts_files.json").write_text(json.dumps(files))
env = {k: v for k, v in os.environ.items() if k not in PROXY}
env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
           TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           T8661_ASSETS=str(assets), HF_HOME=os.environ.get("T8661_HF_HOME", str(assets / "data/hf")))
cfg.update({"ears_script": str(HERE / "ears_nbest.py"), "pylib": str(state), "port": port, "folder": str(state),
            "audio_dir": str(state / "turn_audio"), "tts_python": str(prefix / "tts/bin/python"),
            "tts_worker": str(HERE / "tts_worker.py"), "tts_files": str(state / "tts_files.json"), "tts_env": env,
            "mos_python": str(prefix / "mos/bin/python"), "mos_script": str(HERE / "dnsmos.py")})
(state / "stack_config.json").write_text(json.dumps(cfg, indent=1))
py = str(prefix / "voice/bin/python")
os.chdir(state)
os.execve(py, [py, str(HERE / "stack_server.py"), str(state / "stack_config.json")], env)
