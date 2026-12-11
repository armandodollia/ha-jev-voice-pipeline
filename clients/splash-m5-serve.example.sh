#!/bin/zsh
# Example wrapper for running Splash 1.8.0 persistently on a 24 GiB Apple Silicon Mac
# (e.g. via ~/Library/LaunchAgents) behind the home gateway's `qwen4-m5-pro` route.
#
# Store your random bearer token in ~/.config/splash/api.key (chmod 600) so it is
# passed via SPLASH_API_KEY and never appears in `ps` arguments or plist files.

set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
export SPLASH_API_KEY="$(tr -d '\r\n' < "$HOME/.config/splash/api.key")"

# Replace with your Mac's Tailscale IP / MagicDNS hostname
TS_IP="${SPLASH_TAILSCALE_IP:-100.64.0.10}"
TS_HOST="${SPLASH_TAILSCALE_HOST:-my-mac.tailnet.ts.net}"
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || true)"

ARGS=(
  serve
  --model "bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS"
  --host 0.0.0.0
  --port 8095
  --allowed-host "$TS_IP"
  --allowed-host "$TS_HOST"
  --allowed-host 127.0.0.1
  --allowed-host localhost
  --no-webui
  --served-model-name qwen4-m5-pro
  --announce-served-name
  --max-memory 14G
  --max-context 256K
  --kv-format nvfp4
  --idle-release 10m
  --max-cache-disk-writes 50G
  --default-reasoning-effort low
)
if [[ -n "$LAN_IP" ]]; then
  ARGS+=(--allowed-host "$LAN_IP")
fi

exec /opt/homebrew/bin/splash "${ARGS[@]}"
