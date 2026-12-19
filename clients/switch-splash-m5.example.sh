#!/bin/zsh
set -euo pipefail

TARGET="${1:-}"
case "$TARGET" in
  1m|full|max|1x)
    TARGET="1m"
    WANT_SLOTS=1
    WANT_CTX=524288
    ;;
  512x2|2x512k|512k|256k|swarm|64k|micro|5x32k|32k|16k)
    TARGET="512x2"
    WANT_SLOTS=2
    WANT_CTX=524288
    ;;
  *)
    echo "Usage: $0 <1m|512x2> (1m is the default, old names 256k, 512k, swarm, micro map to 512x2)" >&2
    exit 2
    ;;
esac

KEY="$(tr -d '\r\n' < "$HOME/.config/splash/api.key")"
PROFILE_FILE="$HOME/.config/splash/profile"

check_status() {
  python3 - "$KEY" "$WANT_SLOTS" "$WANT_CTX" <<'PY'
import json, sys, urllib.request
key, want_slots, want_ctx = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
req = urllib.request.Request(
    "http://127.0.0.1:8095/status",
    headers={"Authorization": f"Bearer {key}"},
)
try:
    with urllib.request.urlopen(req, timeout=2.0) as r:
        d = json.loads(r.read())
except Exception:
    sys.exit(1)
# Extract slots / max_context from Splash /status schema (schema_version 8)
budget = ((d.get("memory_plan") or {}).get("budget") or {})
caps = d.get("capabilities") or {}
slots = int(budget.get("concurrent_requests") or d.get("max_concurrent_requests") or d.get("slots_total") or 0)
ctx = int(d.get("maximum_context_tokens") or caps.get("max_context_tokens") or d.get("max_context") or 0)
if slots == want_slots and (ctx == want_ctx or (want_slots == 1 and ctx >= want_ctx)):
    print(json.dumps({"slots_total": slots, "max_context": ctx}))
    sys.exit(0)
sys.exit(1)
PY
}

# Fast no-op if already serving the requested profile
if check_status >/dev/null 2>&1; then
  printf '%s\n' "$TARGET" > "$PROFILE_FILE"
  exit 0
fi

printf '%s\n' "$TARGET" > "$PROFILE_FILE"
UID_NUM="$(id -u)"
launchctl kickstart -k "gui/${UID_NUM}/com.user.splash-m5"

# Wait up to 75 s for Splash to come up on the requested profile
DEADLINE=$(( $(date +%s) + 75 ))
while (( $(date +%s) < DEADLINE )); do
  if curl -fsS --max-time 1.5 http://127.0.0.1:8095/ready >/dev/null 2>&1; then
    if check_status >/dev/null 2>&1; then
      exit 0
    fi
  fi
  sleep 0.4
done

echo "Timed out waiting for Splash M5 Pro profile=${TARGET} (slots=${WANT_SLOTS}, ctx=${WANT_CTX})" >&2
exit 1
