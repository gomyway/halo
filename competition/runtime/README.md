# T8661 voice stack runtime

One command, from a fresh clone on a CUDA host with the weights under `$T8661_ASSETS`:

    bash competition/runtime/install_and_serve.sh

It installs three pinned venvs (`requirements-{voice,tts,mos}.lock`, frozen from the venvs of the measured
cuda-run-r15-a stack) into `competition/runtime/.runtime`, checks every input, verifies or stages the pinned
Kokoro-82M files (revision f3ff1791e), proves the Kokoro worker offline (ready, done, a decodable wav), and
starts the
stack offline on `127.0.0.1:${T8661_PORT:-8765}`: `GET /healthz`, `POST /v1/turn` (audio bytes in, NDJSON stream out).

Stack (unchanged from the measured run): VoiceEdge ears (frozen MOSS-Audio encoder, STT head, KenLM, emotion head)
-> LM8 v2 checkpoint-250 rescorer and the mix2-s1008 brain, two LoRA adapters on one nf4 Qwen/Qwen3-8B@b968826d
-> a private Kokoro-82M worker (child process, stdin/stdout JSON, offline). `stack_server.py`, `tts_worker.py` and
`dnsmos.py` are the files that run used, byte for byte.
