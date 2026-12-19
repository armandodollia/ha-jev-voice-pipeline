# Splash 1.8.1 (Apple Silicon, macOS)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram) · [Swarm Benchmarks](../SWARM_BENCHMARKS.md#apple-m5-pro-splash-181-scaling-and-kv-format) · [basalt_ada](basalt-ada.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Splash](https://github.com/incoai/splash) is a Metal inference engine for Apple Silicon. In this stack, **Splash 1.8.1** runs on a 24 GiB Apple M5 Pro MacBook Pro behind `gateway.py` (and directly on `127.0.0.1:8095` + `:8096` when away from home) under a **`15G` unified memory cap** with `--kv-format nvfp4` and `CodeAgent-v3` (`IQ3_XXS`). Production keeps the **`1m`** profile (`1x 1,048,576`) active for every M5 model name (`m5_max_lanes: 1`), so batches never trigger profile swaps and the Mac stays online concurrently while either Windows PC is busy or gaming.

| Setting | Value |
|---|---|
| Tested hardware | Apple M5 Pro (20-core GPU), 24 GiB unified RAM, macOS 26.5.2 |
| Engine | Splash 1.8.1 (`incoai/tap/splash`) with `incoai/Qwen4-35B-A3B-DFlash2` speculative draft |
| Production model | `Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF` (`IQ3_XXS`, already abliterated) |
| Memory cap | `--max-memory 15G`, `--kv-format nvfp4`, `--offline` |
| Active profile | `1m` (`1x 1,048,576`) for every M5 name (`qwen4-m5-pro`, `-1m`, `-512k`, `-swarm`, `-micro`), `m5_max_lanes: 1` |
| Manual secondary profile | `512x2` (`2x 512K`, `--expert-memory 6656M`), selectable only by hand via `:8096` |
| Idle behavior | `--idle-release 10m` (unwires memory after 10 min idle, wakes in ~1 to 8 s on demand) |
| Measured speed | **116.7 tok/s** peak on `1m`, **93.8 tok/s** live wave median with `nvfp4` KV (vs 85.5 on `int8` KV), 260K prefill in 130 s then 77 tok/s |
| API & Control | Port `8095` OpenAI API (`--served-model-name qwen4-m5-pro`), port `8096` control daemon (`POST /switch`), both authenticated with `SPLASH_API_KEY` |

## 1. Install Splash 1.8.1

Install from Homebrew on Apple Silicon (requires arm64 and macOS 26+):

```zsh
brew install incoai/tap/splash
splash --version
```

The binary installs to `/opt/homebrew/bin/splash`.

## 2. Model Selection (`CodeAgent-v3`)

The M5 Pro runs **`Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF`** (`IQ3_XXS`) with `incoai/Qwen4-35B-A3B-DFlash2`, matching the `CodeAgent-v3` fine-tune on the RTX 4090 and RTX 3080:

1. **Consistent coding and `run_python` behavior:** Keeps thinking concise on coding and security prompts so `gvs5h-local` routes `run_python` uniformly across all three Qwen4 nodes (see [programmatic tool benchmarks](../benchmarks-programmatic-tools.md)).
2. **Built-in abliteration without Splash cvec support:** Splash does not load runtime control vectors (`--cvec`), so running an abliterated fine-tune avoids refusals on reverse-engineering and security tasks.
3. **Text-only pack by default:** The `CodeAgent-v3` pack ships without a vision projector. `splash-m5-serve.example.sh` leaves vision enabled on `1m` if an `mmproj` is present and passes `--language-only` on `512x2`.

Pre-download the model into `~/models/codeagent-v3` once before enabling `--offline`:

```zsh
splash pull Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF
```

For the earlier 4-way candidate shootout (`ThinkingCap`, `Splash-4bit`, `MLX`) and the historical `13G` 4-profile sweep, see [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram).

## 3. Splash 1.8.1 Reasoning Effort and Budget Fixes

Two Splash `1.8.1` quirks are handled in both `scripts/gateway.py` (`prepare_splash_m5`) and `gvs5h_local/gateway.py` (`_apply_reasoning_params`):

1. **Silent `medium` -> `high` upcast:** Qwen4's chat template in Splash defines `low`, `high`, and `xhigh`, so Splash silently aliases `reasoning_effort="medium"` to `"high"`, overriding `--default-reasoning-effort low`. Both layers rewrite `"medium"` to `"low"` for M5 Pro Splash models (`"high"` and `"xhigh"` pass through unchanged).
2. **Thinking budget field name:** Splash `1.8.1` ignores `reasoning_budget_tokens` and reads `thinking_token_budget`. Both layers forward `thinking_token_budget` for M5 Pro Splash requests.

## 4. Why Production Locks `1m` (`m5_max_lanes: 1`)

Live concurrency sweeps on the 24 GiB M5 Pro showed that adding lanes did not increase aggregate throughput ([Swarm Benchmarks](../SWARM_BENCHMARKS.md#apple-m5-pro-splash-181-scaling-and-kv-format)):

| Profile | Slots x Context | Memory Cap / KV | Measured Throughput | Status |
|---|---|---|---|---|
| **`1m`** | `1x 1,048,576` (`--max-context auto`) | `15G`, `nvfp4` | **116.7 tok/s** peak, **93.8 tok/s** live median (52% experts vs 85.5 tok/s on `int8` KV) | **Production default for all M5 names** |
| `512x2` | `2x 512K` (`--expert-memory 6656M`) | `15G`, `nvfp4` | 103 to 109 tok/s total across 1 to 4 streams (2nd request waits 14 to 34 s for a memory claim) | Manual only via `:8096` |

Wider historical profiles (`4x 64K` at 91.5 tok/s, `5x 32K` at 87.9, `6x 16K` at 74.2, `7x 16K` at 59.5, `6x 32K` at 42.1) all slowed down as extra slots evicted routed experts from unified RAM. Running `1m` for every M5 model name eliminates profile swaps completely and gives every batch arm up to 1M context.

## 5. Bearer Key, Scripts, and Control Daemon (`:8096`)

Create a random bearer token and install the three scripts from `clients/`:

```zsh
mkdir -p ~/.config/splash ~/.local/bin
openssl rand -base64 32 > ~/.config/splash/api.key
chmod 600 ~/.config/splash/api.key
printf '1m\n' > ~/.config/splash/profile

cp clients/splash-m5-serve.example.sh ~/.local/bin/splash-m5-serve.sh
cp clients/switch-splash-m5.example.sh ~/.local/bin/switch-splash-m5.sh
cp clients/splash-m5-control.example.py ~/.local/bin/splash-m5-control.py
chmod +x ~/.local/bin/splash-m5-serve.sh ~/.local/bin/switch-splash-m5.sh ~/.local/bin/splash-m5-control.py
```

Edit `--allowed-host` entries in `~/.local/bin/splash-m5-serve.sh` to match your Mac's Tailscale IP and MagicDNS hostname.

- `switch-splash-m5.sh <1m|512x2>` checks `/status` (no-op if already active), writes `~/.config/splash/profile`, kickstarts the Splash LaunchAgent, and polls `/ready` + `/status` until the requested profile matches (~4.6 to 7.1 s with `--offline` and `ThrottleInterval=2`).
- `splash-m5-control.py` listens on `:8096` (authenticated with `~/.config/splash/api.key`) and exposes `GET /health`, `GET /profile`, and `POST /switch {"profile": "1m" | "512x2"}`. `gateway.py` (`SplashM5Coordinator`) drains in-flight M5 Pro requests to zero before triggering a manual switch so active streams are never interrupted.

## 6. Run Persistently via LaunchAgents

Install both LaunchAgents from `clients/` after replacing `/Users/<user>/` with your macOS home path (`ThrottleInterval` is set to `2` in `com.user.splash-m5.example.plist` so profile restarts do not wait 30 seconds):

```zsh
cp clients/com.user.splash-m5.example.plist ~/Library/LaunchAgents/com.user.splash-m5.plist
cp clients/com.user.splash-m5-control.example.plist ~/Library/LaunchAgents/com.user.splash-m5-control.plist

launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.user.splash-m5.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.user.splash-m5-control.plist
```

Smoke test both daemons:

```zsh
curl -s http://127.0.0.1:8095/health
curl -s http://127.0.0.1:8096/health
```

## 7. Wire into Control-Plane `gateway.py` and Offline Local Mode

1. Copy `~/.config/splash/api.key` to `gateway/backend-keys/m5-splash.txt` on the Linux control plane (`chmod 600`).
2. Set `m5_splash_url` in `control-plane/gateway.example.json` (or `GATEWAY_M5_SPLASH_URL`) to `http://<mac-tailnet-ip>:8095`. `gateway.py` derives the `:8096` control URL from the same host automatically and maps every M5 alias (`qwen4-m5-pro`, `qwen4-m5-pro-1m`, `qwen4-m5-pro-512k`, `qwen4-m5-pro-swarm`, `qwen4-m5-pro-micro`) to the active `1m` profile.
3. `gvs5h-local` gates the M5 Pro on Splash's own memory governor (`m5_max_lanes: 1`) rather than one-shot macOS free-RAM percentages, so transient macOS cache pressure does not falsely strip the Mac from batch pools.
4. **Offline / away-from-home T3 Code mode:** when the home gateway is unreachable (or when `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1` is set), `gvs5h-local` and `gvs5h-acp` fall back straight to `http://127.0.0.1:8095/v1` (`mbp-1m`, `1x 1M`) with zero PS5 timeout stalls or profile swaps.

## 8. Benchmark and Caveats

Run the 6-task M5 Pro suite locally with:

```zsh
python3 eval/bench_splash_m5.py
```

Caveats:

- **Cold wake latency:** after 10 minutes idle, `--idle-release 10m` unwires RAM. The first request after idle takes ~1 to 8 s to re-wire before streaming starts.
- **Cold vs warm SSD reads:** Splash streams non-resident experts and BF16 PLE weights from NVMe via read-only mmap (`--max-cache-disk-writes 50G` caps cache writes). The first cold wave after a reboot reads experts from SSD (~48 tok/s), then stabilizes around **93.8 tok/s** median (**116.7 tok/s** peak) once hot in the macOS page cache.
- **Laptop sleep:** if the MacBook lid closes or sleeps, `/health` stops answering and `gateway.py` / `gvs5h-local` automatically route around the Mac until it wakes.
- **Host header check:** Splash rejects requests whose `Host` header is not in `--allowed-host`. Update `splash-m5-serve.sh` and kickstart the LaunchAgent if your Tailscale IP or hostname changes.
- **No `/v1/decision`:** keep Jev decisions on the PS5 (`PS5LM`) or a `llama-server` worker.
