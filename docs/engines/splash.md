# Splash 1.8.1 (Apple Silicon, macOS, 4-Profile Auto-Swap)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram) · [basalt_ada](basalt-ada.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Splash](https://github.com/incoai/splash) is a Metal inference engine for Apple Silicon. In this stack, **Splash 1.8.1** runs on a 24 GiB Apple M5 Pro MacBook Pro behind `gateway.py` (and directly on `127.0.0.1:8095` + `:8096` when away from home) with four automatically swapped profiles under a **`13G` unified memory cap**: **`1m`** (`1x` full 1M context + vision ON), **`256k`** (`2x 256K` default, text-only), **`swarm`** (`4x 64K`, text-only), and **`micro`** (`5x 32K`, text-only, zero KV spill). Because it runs independently of the desktop GPUs, it executes concurrently alongside the RTX 4090 and RTX 3080 and stays up while either gaming PC is busy.

| Setting | Value |
|---|---|
| Tested hardware | Apple M5 Pro (20-core GPU), 24 GiB unified RAM, macOS 26.5.2 |
| Engine | Splash 1.8.1 (`incoai/tap/splash`) with `incoai/Qwen4-35B-A3B-DFlash2` speculative draft |
| Production model | `Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF` (Apache 2.0, 2-shard GSQ-RCO `IQ3_XXS` + 40.96 GB BF16 PLE + 902 MB BF16 `mmproj`) |
| Memory cap | `--max-memory 13G` (leaves ~11 GiB for macOS and desktop apps) |
| Profiles | `1m` (`1x 1,048,576`, vision ON), `256k` (`2x 256K`, default), `swarm` (`4x 64K`), `micro` (`5x 32K`, `--ple-memory 256M --expert-memory 4900M`), `--kv-format nvfp4 --offline` |
| Idle behavior | `--idle-release 10m` (unwires memory after 10 min idle, wakes in ~1 to 8 s on demand) |
| Swap speed | **4.55 to 7.14 s** end-to-end (`--offline` + LaunchAgent `ThrottleInterval=2`) |
| Measured speed | **93 to 117.5 tok/s** tool turns (`effort low`), **91.5 tok/s** warm aggregate on `4x 64K` (`swarm`), **87.9 tok/s** peak on `5x 32K` (`micro`), **1.32 s** PNG vision response on `1m` |
| API & Control | Port `8095` OpenAI API (`--served-model-name qwen4-m5-pro`), port `8096` profile daemon (`POST /switch`), both authenticated with `SPLASH_API_KEY` |

## 1. Install Splash 1.8.1

Install from Homebrew on Apple Silicon (requires arm64 and macOS 26+):

```zsh
brew install incoai/tap/splash
splash --version
```

The binary installs to `/opt/homebrew/bin/splash`.

## 2. Model Selection and Upgrade to `ShortThink-CodeAgent-GSQ-RCO`

An initial 4-way candidate shootout ran on Splash `1.8.0` (`14G` cap) across `ThinkingCap-Qwen4-35B-A3B:IQ3_XXS`, `Qwen4-35B-A3B-Splash-4bit` MXFP4, `ThinkingCap:IQ4_XS`, and `mlx-community/Qwen4-35B-A3B-3bit`. Full historical per-task numbers live in [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram).

Production then upgraded to **`Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF`** (with `mmproj-Qwen4-35B-A3B-BF16.gguf` and `incoai/Qwen4-35B-A3B-DFlash2`) for three reasons:

1. **Short-think coding efficiency:** Thinking dropped to 64 to 78 characters on coding prompts (and 172 characters on ARM32 security audits) instead of overthinking inline scripts. On `gvs5h-local` `run_python` vs `standard`, `run_python` now saves **30.0% prompt tokens** and **17.8% completion tokens** on M5 Pro, unifying `run_python` across all three Qwen4 nodes.
2. **Built-in abliteration without Splash cvec support:** Splash does not load runtime control vectors (`--cvec`), so security/RE prompts on stock Qwen4 triggered refusals. `ShortThink-CodeAgent` answers ARM32 stack-overflow audits cleanly with zero refusals or disclaimers.
3. **Full BF16 `mmproj` compatibility:** Vision loads natively on the `1m` tier (~902 MiB) while `--language-only` keeps vision completely unloaded on `256k`, `swarm`, and `micro` so routed expert residency stays at 42 to 43%.

Pre-download the model and `mmproj` once before enabling `--offline`:

```zsh
splash pull Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF
```

## 3. Splash 1.8.1 Reasoning Effort and Budget Fixes

Two Splash `1.8.1` quirks were fixed in both `scripts/gateway.py` (`prepare_splash_m5`) and `gvs5h_local/gateway.py` (`_apply_reasoning_params`):

1. **Silent `medium` -> `high` upcast:** Qwen4's chat template in Splash defines `low`, `high`, and `xhigh`, so Splash silently aliases `reasoning_effort="medium"` to `"high"`, overriding `--default-reasoning-effort low`. Both layers now rewrite `"medium"` to `"low"` for M5 Pro Splash models (`"high"` and `"xhigh"` still pass through unchanged).
2. **Thinking budget field name:** Splash `1.8.1` ignores `reasoning_budget_tokens` and reads `thinking_token_budget`. Both layers forward `thinking_token_budget` for M5 Pro Splash requests.

## 4. 4-Profile Ladder (`13G` Cap)

`~/.config/splash/profile` holds a single profile name (`1m`, `256k`, `swarm`, or `micro`) read by `splash-m5-serve.sh` on launch. Vision defaults to ON only in `1m` and OFF (`--language-only`) in all other profiles (overridable via `~/.config/splash/vision` set to `on` or `off`).

| Profile | Gateway model ID | Slots x context | Vision | Routed experts in RAM | Resident KV tokens | Swap time | Measured throughput |
|---|---|---|---|---:|---:|---:|---|
| **`1m`** | `qwen4-m5-pro-1m` (alias `qwen4-m5-pro-512k`) | `1x 1,048,576` (`--max-context auto`) | **ON** (902 MiB `mmproj`) | 33% (3,382/10,240) | 294,897 (spills to 1M) | 4.66 s | 1.32 s PNG vision test |
| **`256k`** (default) | `qwen4-m5-pro` | `2x 262,144` | OFF | **43%** (4,462/10,240) | 172,017 | 4.55 s | 93 to 117.5 tok/s tool turns |
| **`swarm`** | `qwen4-m5-pro-swarm` | `4x 65,536` | OFF | **43%** (4,447/10,240) | 147,441 | 7.14 s | **91.5 tok/s** warm agg (6-task wave, 20.14 s) |
| **`micro`** | `qwen4-m5-pro-micro` | `5x 32,768` (`--ple-memory 256M --expert-memory 4900M`) | OFF | 39 to 42% | **286,720** (0 KV spill) | 5.68 s | 77.3 to 87.9 tok/s agg (6-task wave, 18.54 to 23.69 s) |

> **December 2026 production update:** After switching to `CodeAgent-v3` (`15G` cap, `--kv-format nvfp4`) and measuring live wave concurrency (`1m` at **116.7 tok/s** peak and **93.8 tok/s** live median vs **85.5 tok/s** on `int8` KV, while `512x2` stayed flat at 103 to 109 tok/s total with the second stream waiting 14 to 34s for a memory claim), production runs `1m` (1 lane x 1M) for every M5 model name with `m5_max_lanes: 1` and `512x2` available manually via `:8096`. See [Swarm & cluster benchmarks](../SWARM_BENCHMARKS.md#apple-m5-pro-splash-181-scaling-and-kv-format).

Why `4x 64K` (`swarm`) won the earlier 4-profile sweep under `13G`: warm `4x 64K` beat `5x 32K` on aggregate throughput (**91.5 vs 77.3 tok/s**) while doubling per-slot context to 64K, and `6x 16K` (74.2 tok/s, 35% experts), `7x 16K` (59.5 tok/s, 33% experts), and `6x 32K` (42.1 tok/s, 38% experts) all degraded as extra lanes evicted routed experts.

## 5. Bearer Key, Scripts, and Control Daemon (`:8096`)

Create a random bearer token and install the three scripts from `clients/`:

```zsh
mkdir -p ~/.config/splash ~/.local/bin
openssl rand -base64 32 > ~/.config/splash/api.key
chmod 600 ~/.config/splash/api.key
printf '256k\n' > ~/.config/splash/profile

cp clients/splash-m5-serve.example.sh ~/.local/bin/splash-m5-serve.sh
cp clients/switch-splash-m5.example.sh ~/.local/bin/switch-splash-m5.sh
cp clients/splash-m5-control.example.py ~/.local/bin/splash-m5-control.py
chmod +x ~/.local/bin/splash-m5-serve.sh ~/.local/bin/switch-splash-m5.sh ~/.local/bin/splash-m5-control.py
```

Edit `--allowed-host` entries in `~/.local/bin/splash-m5-serve.sh` to match your Mac's Tailscale IP and MagicDNS hostname.

- `switch-splash-m5.sh <256k|1m|swarm|micro>` checks `/status` (no-op if already active), writes `~/.config/splash/profile`, kickstarts the Splash LaunchAgent, and polls `/ready` + `/status` until the requested slot count and context match (~4.6 to 7.1 s with `--offline` and `ThrottleInterval=2`).
- `splash-m5-control.py` listens on `:8096` (authenticated with `~/.config/splash/api.key`) and exposes `GET /health`, `GET /profile`, and `POST /switch {"profile": "256k" | "1m" | "swarm" | "micro"}`. `gateway.py` (`SplashM5Coordinator`) drains in-flight M5 Pro requests to zero before triggering a swap so active streams are never interrupted.

## 6. Run Persistently via LaunchAgents

Install both LaunchAgents from `clients/` after replacing `/Users/<user>/` with your macOS home path (note `ThrottleInterval` is set to `2` in `com.user.splash-m5.example.plist` so rapid back-to-back profile swaps do not wait 30 seconds):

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
2. Set `m5_splash_url` in `control-plane/gateway.example.json` (or `GATEWAY_M5_SPLASH_URL`) to `http://<mac-tailnet-ip>:8095`. `gateway.py` derives the `:8096` control URL from the same host automatically and exposes `qwen4-m5-pro-1m` (`1x 1M + vision`, alias `qwen4-m5-pro-512k`), `qwen4-m5-pro` (`2x 256K`), `qwen4-m5-pro-swarm` (`4x 64K`), and `qwen4-m5-pro-micro` (`5x 32K`).
3. `gvs5h-local` checks macOS free memory (`min_mac_free_pct: 15`) and skips the MacBook automatically if free RAM drops below 15%.
4. **Offline / away-from-home T3 Code mode:** when the home gateway is unreachable (or when `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1` is set), `gvs5h-local` and `gvs5h-acp` automatically fall back to `http://127.0.0.1:8095/v1` + `http://127.0.0.1:8096/switch` with zero PS5 timeout stalls, routing >240K-char or image prompts automatically to `1m` (`mbp-1m`).

## 8. Benchmark and Caveats

Run the 6-task M5 Pro suite locally with:

```zsh
python3 eval/bench_splash_m5.py
```

Caveats:

- **Cold wake latency:** after 10 minutes idle, `--idle-release 10m` unwires RAM. The first request after idle takes ~1 to 8 s to re-wire before streaming starts.
- **Cold vs warm SSD reads:** Splash streams non-resident experts and BF16 PLE weights from NVMe via read-only mmap (`--max-cache-disk-writes 50G` caps cache writes). The first cold wave after a reboot or swap reads experts from SSD (~48 tok/s), then stabilizes around **91.5 tok/s** once hot in the macOS page cache.
- **Laptop sleep:** if the MacBook lid closes or sleeps, `/health` stops answering and `gateway.py` / `gvs5h-local` automatically route around the Mac until it wakes.
- **Host header check:** Splash rejects requests whose `Host` header is not in `--allowed-host`. Update `splash-m5-serve.sh` and kickstart the LaunchAgent if your Tailscale IP or hostname changes.
- **No `/v1/decision`:** keep Jev decisions on the PS5 (`PS5LM`) or a `llama-server` worker.
