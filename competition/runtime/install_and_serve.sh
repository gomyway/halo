#!/usr/bin/env bash
# T8661 voice stack, one command: install three pinned venvs, verify or stage the pinned Kokoro files, prove the TTS
# worker offline (ready, done, a decodable wav), then start the stack offline on 127.0.0.1:$T8661_PORT.
#   GET  /healthz   readiness, GPU memory, turn counters
#   POST /v1/turn   body = audio bytes (wav/flac); NDJSON stream: ears, rescored (transcript), brain_first_token,
#                   first_clause, tts_first_audio; the full reply and its audio land in $T8661_STATE/tails.jsonl
# Only the install and staging steps use the network.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export T8661_ASSETS="${T8661_ASSETS:-/data/workstreams/T8661/work}"
export T8661_RUNTIME_PREFIX="${T8661_RUNTIME_PREFIX:-$HERE/.runtime}"
export T8661_STATE="${T8661_STATE:-$T8661_RUNTIME_PREFIX/state}"
export T8661_PORT="${T8661_PORT:-8765}"
mkdir -p "$T8661_STATE"
UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="$HOME/.local/bin/uv"
if [ ! -x "$UV" ]; then python3 -m pip install --user -q uv; UV="$HOME/.local/bin/uv"; fi
install_venv() {
  local py="$T8661_RUNTIME_PREFIX/$1/bin/python" lock="$HERE/requirements-$1.lock" idx=() t
  [ -x "$py" ] || "$UV" venv -q --python 3.12 "$T8661_RUNTIME_PREFIX/$1"
  # the pytorch index only for a lock that pins a +cuNNN wheel; else PyPI alone (its torch is the build that ran)
  for t in $(grep -o '+cu[0-9]*' "$lock" | sort -u); do
    idx+=(--extra-index-url "https://download.pytorch.org/whl/${t#+}")
  done
  "$UV" pip install -q --no-deps --python "$py" --index-strategy unsafe-best-match ${idx[@]+"${idx[@]}"} -r "$lock"
}
set +e
(
  set -e
  if [ "${T8661_NATIVE_PROBE:-0}" = 1 ]; then
    # only the pinned TTS env, then the same check and the same offline worker proof as a full install
    install_venv tts
    "$T8661_RUNTIME_PREFIX/tts/bin/python" "$HERE/serve.py" --check
  else
    install_venv voice
    install_venv tts
    install_venv mos
    "$T8661_RUNTIME_PREFIX/voice/bin/python" "$HERE/serve.py" --check
  fi
  "$T8661_RUNTIME_PREFIX/tts/bin/python" "$HERE/tts_probe.py" "$T8661_STATE"
)
rc=$?
set -e
echo "$rc" > "$T8661_STATE/install.exit"
if [ "$rc" -ne 0 ]; then echo "install failed: exit $rc" >&2; exit "$rc"; fi
if [ "${T8661_NATIVE_PROBE:-0}" = 1 ]; then echo "native probe passed"; exit 0; fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY
exec "$T8661_RUNTIME_PREFIX/voice/bin/python" "$HERE/serve.py"
