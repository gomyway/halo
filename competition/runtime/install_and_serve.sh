#!/usr/bin/env bash
# T8661 voice stack, one command: install its three pinned venvs, then start it on 127.0.0.1:$T8661_PORT.
#   GET  /healthz   readiness, GPU memory, turn counters
#   POST /v1/turn   body = audio bytes (wav/flac); NDJSON stream: ears, rescored (transcript), brain_first_token,
#                   first_clause, tts_first_audio; full reply + its audio land in $T8661_STATE/tails.jsonl
# The stack itself runs offline (HF/TRANSFORMERS offline, proxies unset). Only the install step uses the network.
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
  install_venv voice
  install_venv tts
  install_venv mos
  "$T8661_RUNTIME_PREFIX/voice/bin/python" "$HERE/serve.py" --check
)
rc=$?
set -e
echo "$rc" > "$T8661_STATE/install.exit"
if [ "$rc" -ne 0 ]; then echo "install failed: exit $rc" >&2; exit "$rc"; fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY
exec "$T8661_RUNTIME_PREFIX/voice/bin/python" "$HERE/serve.py"
