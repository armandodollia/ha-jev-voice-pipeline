# Splash 1.8.0 (Apple Silicon, macOS)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-180-24-gib-unified-ram) · [basalt_ada](basalt-ada.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Splash](https://github.com/incoai/splash) is a Metal inference engine for Apple Silicon. In this stack, Splash 1.8.0 runs on a 24 GiB Apple M5 Pro MacBook Pro behind the Windows orchestrator's `gateway.py` (`qwen4-m5-pro`). Because it runs as an independent external backend with no `requireTier`, it serves requests in parallel with both the RTX 4090 and RTX 3080, and stays available even while the 4090 is gaming.

| Setting | Value |
|---|---|
| Tested hardware | Apple M5 Pro (20-core GPU), 24 GiB unified RAM, macOS 26.5.2 |
| Engine | Splash 1.8.0 (`incoai/tap/splash`) with `incoai/Qwen4-35B-A3B-DFlash2` speculative draft |
| Winner model | `bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` (26.0 GiB on disk) |
| Memory cap | `--max-memory 14G` (49% of experts resident in RAM, PLE table streams from SSD) |
| Context & KV | `--max-context 256K`, `--kv-format nvfp4` |
| Idle behavior | `--idle-release 10m` (releases wired memory after 10 min idle, wakes in ~1 to 8 s on demand) |
| Measured speed | **120.8 tok/s** sustained decode, **109.4 tok/s** at 20K context, **2,322 tok/s** 20K prefill, **5/5** suite pass |
| API | OpenAI-compatible on port 8095 (`--served-model-name qwen4-m5-pro`), protected by `SPLASH_API_KEY` |

## 1. Install Splash 1.8.0

Install from Homebrew on Apple Silicon (requires arm64 and macOS 26+):

```zsh
brew install incoai/tap/splash
splash --version
```

The binary installs to `/opt/homebrew/bin/splash`.

## 2. Model Selection

Four `Qwen4-35B-A3B` candidates were benchmarked on the 24 GiB M5 Pro with Splash 1.8.0, `incoai/Qwen4-35B-A3B-DFlash2`, `--max-memory 14G`, `--max-context 256K`, and `--kv-format nvfp4`. Full per-task metrics live in [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-180-24-gib-unified-ram).

| Candidate (disk size) | Experts in RAM (14G cap) | Avg decode | Sustained decode | 20K decode | 20K prefill | Coding (900 cap) | Suite pass |
|---|---:|---:|---:|---:|---:|---|---|
| **`ThinkingCap-Qwen4-35B-A3B:IQ3_XXS`** (26.0 GiB) | **49%** | **116.2/s** | **120.8/s** | **109.4/s** | 2,322/s | **Clean stop (716 tok)** | **5/5** |
| `Duckets/Qwen4-35B-A3B-Splash-4bit` MXFP4 (28.4 GiB) | 45% | 106.7/s | 109.8/s | 84.2/s | 2,452/s | Overthought (hit 900) | 4/5 |
| `ThinkingCap-Qwen4-35B-A3B:IQ4_XS` (30.0 GiB) | 36% | 83.8/s | 82.0/s | 86.8/s | 2,256/s | Truncated (hit 900) | 4/5 |
| `mlx-community/Qwen4-35B-A3B-3bit` Affine (23.5 GiB) | 57% | 110.9/s | 87.7/s | 112.9/s | 2,434/s | 0 content (hit 900) | 2/5 |

`bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` won on both speed and accuracy. It kept 49% of experts inside the 14 GiB cap, ran 30% faster at 20K context than MXFP4 (109.4 vs 84.2 tok/s), and was the only candidate to pass all 5 tasks and finish the coding fix under the 900-token cap.

Splash downloads both the GGUF and the matching `incoai/Qwen4-35B-A3B-DFlash2` draft weights on first start.

## 3. Why These Memory and Cache Flags Work on 24 GiB

A 24 GiB laptop still has to run browsers, terminals, and an IDE without heavy swap pressure. These flags keep Splash polite while preserving 256K context:

- `--max-memory 14G`: hard ceiling on Splash's wired unified memory, leaving ~10 GiB for macOS and desktop apps.
- `--max-context 256K --kv-format nvfp4`: keeps the KV cache small enough to fit a 256K window inside the 14 GiB budget without sacrificing 20K recall (5/5 hits).
- `--idle-release 10m`: automatically unwires model memory after 10 minutes without a request. When the next request arrives, Splash re-wires and responds in ~1 to 8 s, so you can leave the LaunchAgent loaded all day.
- `--max-cache-disk-writes 50G`: caps prompt-cache SSD writes so long agent sessions do not burn through disk space or write endurance.
- `--default-reasoning-effort low`: fast default when a client omits `reasoning_effort`, while still honoring per-request `none`, `low`, `medium`, `high`, or `xhigh`.

## 4. Bearer Key and Serve Script

Create a random bearer token and lock down its permissions so it never shows up in `ps` output or plist files:

```zsh
mkdir -p ~/.config/splash ~/.local/bin
openssl rand -base64 32 > ~/.config/splash/api.key
chmod 600 ~/.config/splash/api.key
```

Copy [`clients/splash-m5-serve.example.sh`](../../clients/splash-m5-serve.example.sh) to `~/.local/bin/splash-m5-serve.sh` and make it executable:

```zsh
cp clients/splash-m5-serve.example.sh ~/.local/bin/splash-m5-serve.sh
chmod +x ~/.local/bin/splash-m5-serve.sh
```

The wrapper reads `~/.config/splash/api.key` into `SPLASH_API_KEY`, detects the active Wi-Fi/LAN address from `ipconfig getifaddr en0`, and passes `--allowed-host` for your Tailscale IP, Tailscale MagicDNS hostname, `127.0.0.1`, `localhost`, and the LAN IP. Edit `TS_IP` and `TS_HOST` inside the script (or set `SPLASH_TAILSCALE_IP` and `SPLASH_TAILSCALE_HOST` in its environment) to match your Mac's tailnet identity.

Quick smoke test from the Mac:

```zsh
~/.local/bin/splash-m5-serve.sh
# in another terminal:
curl -s http://127.0.0.1:8095/health
```

## 5. Run Persistently via LaunchAgent

Copy [`clients/com.user.splash-m5.example.plist`](../../clients/com.user.splash-m5.example.plist) to `~/Library/LaunchAgents/com.user.splash-m5.plist` and replace `YOUR_USER` with your macOS username (twice: `ProgramArguments` and log paths).

Load and check it:

```zsh
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.user.splash-m5.plist
launchctl print gui/$(id -u)/com.user.splash-m5 | head -n 25
tail -n 30 ~/Library/Logs/splash-m5.log
```

To restart or remove it later:

```zsh
launchctl kickstart -k gui/$(id -u)/com.user.splash-m5
launchctl bootout gui/$(id -u)/com.user.splash-m5
```

## 6. Wire into `gateway.py` and `config.json`

1. Copy the bearer token from `~/.config/splash/api.key` onto the Windows orchestrator at `backend-keys\m5-splash.txt` (the `backend-keys\` folder is git-ignored). Transfer it out of band (for example via Taildrop).
2. Add the `qwen4-m5-pro` entry to `gateway.models` in `config.json` (already included in [`config.example.json`](../../config.example.json)):

```json
{
  "id": "qwen4-m5-pro",
  "name": "ThinkingCap Qwen4 35B-A3B IQ3_XXS (Splash, remote Apple Silicon)",
  "kind": "chat",
  "url": "http://<mac-box>.<your-tailnet>.ts.net:8095",
  "backendModel": "qwen4-m5-pro",
  "backendKeyFile": "backend-keys\\m5-splash.txt",
  "healthCheck": true,
  "whenDown": "fail",
  "ctx": 262144
}
```

Key details:

- **No `requireTier`**: Splash is independent of the Windows VRAM tier supervisor. It runs concurrently with the RTX 4090 and RTX 3080, and keeps serving while the 4090 unloads for games.
- **Session affinity headers**: `scripts/gateway.py` forwards `BASALT_SESSION_HEADERS` (`x-llm-flow-id`, `x-session-id`, `x-session-affinity`, and related headers) to Splash as well as Basalt, keeping multi-turn prompt caches warm per session.
- **Clients**: [`clients/opencode.example.json`](../../clients/opencode.example.json), [`clients/hermes-config.example.yaml`](../../clients/hermes-config.example.yaml), and [`clients/hermes_acp_bridge.py`](../../clients/hermes_acp_bridge.py) all include `qwen4-m5-pro`.

## 7. Benchmark and Caveats

To reproduce the 6-task M5 Pro benchmark locally on your Mac:

```zsh
python3 eval/bench_splash_m5.py
```

Caveats:

- **Cold wake latency**: after 10 minutes idle, `--idle-release 10m` unwires RAM. The first request after idle takes ~1 to 8 s to re-wire before streaming starts.
- **Laptop sleep**: if the MacBook lid closes or the machine sleeps, `/health` stops answering and the gateway returns 503 (`whenDown: "fail"`) for `qwen4-m5-pro` until it wakes.
- **Host header check**: Splash rejects requests whose `Host` header is not in `--allowed-host`. If you change Tailscale hostnames or switch networks, update `splash-m5-serve.sh` and restart the LaunchAgent.
- **No `/v1/decision`**: keep Jev decisions on the RTX 3080 worker ([README > Jev decisions on a worker](../../README.md#jev-decisions-on-a-worker)).
