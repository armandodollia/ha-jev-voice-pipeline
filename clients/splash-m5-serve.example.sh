#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
export SPLASH_API_KEY="$(tr -d '\r\n' < "$HOME/.config/splash/api.key")"
PROFILE_FILE="$HOME/.config/splash/profile"
VISION_FILE="$HOME/.config/splash/vision"
PROFILE="1m"
MAX_MEM="13G"
if [[ -f "$PROFILE_FILE" ]]; then
  PROFILE="$(tr -d '[:space:]' < "$PROFILE_FILE" | tr '[:upper:]' '[:lower:]')"
fi
case "$PROFILE" in
  1m|full|max|1x)
    # 1m (default): one request, native 1M window, vision on
    MAX_CTX="auto"
    MAX_CONC="1"
    MAX_MEM="15G"
    VISION_DEFAULT="on"
    EXTRA_ARGS=()
    ;;
  *)
    # 512x2 (manual only: 2 lanes x 512K, a second lane waits on memory and adds no throughput)
    MAX_CTX="512K"
    MAX_CONC="2"
    MAX_MEM="15G"
    VISION_DEFAULT="off"
    EXTRA_ARGS=(--expert-memory 6656M)
    ;;
esac
VISION_MODE="$VISION_DEFAULT"
if [[ -f "$VISION_FILE" ]]; then
  V_OVERRIDE="$(tr -d '[:space:]' < "$VISION_FILE" | tr '[:upper:]' '[:lower:]')"
  case "$V_OVERRIDE" in
    on|1|true|yes) VISION_MODE="on" ;;
    off|0|false|no) VISION_MODE="off" ;;
  esac
fi
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
ARGS=(
  serve
  --model "Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF"
  --model-dir "$HOME/models/codeagent-v3"
  --offline
  --host 0.0.0.0
  --port 8095
  --allowed-host 100.64.0.10
  --allowed-host your-macbook.your-tailnet.ts.net
  --allowed-host your-macbook.local
  --allowed-host 127.0.0.1
  --allowed-host localhost
  --no-webui
  --served-model-name qwen4-m5-pro
  --announce-served-name
  --max-memory "$MAX_MEM"
  --max-context "$MAX_CTX"
  --max-concurrent-requests "$MAX_CONC"
  --kv-format nvfp4
  --idle-release 10m
  --max-cache-disk-writes 50G
  --default-reasoning-effort low
)
if [[ "$VISION_MODE" == "off" ]]; then
  ARGS+=(--language-only)
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  ARGS+=("${EXTRA_ARGS[@]}")
fi
if [[ -n "$LAN_IP" ]]; then
  ARGS+=(--allowed-host "$LAN_IP")
fi
exec /opt/homebrew/bin/splash "${ARGS[@]}"
