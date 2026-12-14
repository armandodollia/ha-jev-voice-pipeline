#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
export SPLASH_API_KEY="$(tr -d '\r\n' < "$HOME/.config/splash/api.key")"
PROFILE_FILE="$HOME/.config/splash/profile"
PROFILE="256k"
if [[ -f "$PROFILE_FILE" ]]; then
  PROFILE="$(tr -d '[:space:]' < "$PROFILE_FILE" | tr '[:upper:]' '[:lower:]')"
fi
case "$PROFILE" in
  swarm|32k|micro|16k)
    MAX_CTX="32K"
    MAX_CONC="4"
    ;;
  *)
    MAX_CTX="256K"
    MAX_CONC="2"
    ;;
esac
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
ARGS=(
  serve
  --model "bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS"
  --host 0.0.0.0
  --port 8095
  --allowed-host 100.64.0.10
  --allowed-host mac-m5.your-tailnet.ts.net
  --allowed-host mac-m5.local
  --allowed-host 127.0.0.1
  --allowed-host localhost
  --no-webui
  --served-model-name qwen4-m5-pro
  --announce-served-name
  --max-memory 11G
  --max-context "$MAX_CTX"
  --max-concurrent-requests "$MAX_CONC"
  --kv-format nvfp4
  --idle-release 10m
  --max-cache-disk-writes 50G
  --default-reasoning-effort low
)
if [[ -n "$LAN_IP" ]]; then
  ARGS+=(--allowed-host "$LAN_IP")
fi
exec /opt/homebrew/bin/splash "${ARGS[@]}"
