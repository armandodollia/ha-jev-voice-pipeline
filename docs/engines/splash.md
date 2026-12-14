# Splash 1.8.1 (Apple Silicon, macOS, Dual-Profile Auto-Swap)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram) · [basalt_ada](basalt-ada.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Splash](https://github.com/incoai/splash) is a Metal inference engine for Apple Silicon. In this stack, **Splash 1.8.1** runs on a 24 GiB Apple M5 Pro MacBook Pro behind the control-plane `gateway.py` with two automatically swapped profiles: **`2x 256K`** (`qwen4-m5-pro`, default) and **`4x 32K`** (`qwen4-m5-pro-swarm`, rapid auto-swap via `:8096`). Because it runs independently of the desktop GPUs, it executes concurrently alongside the RTX 4090 and RTX 3080 and stays up while either gaming PC is busy.

| Setting | Value |
|---|---|
| Tested hardware | Apple M5 Pro (20-core GPU), 24 GiB unified RAM, macOS 26.5.2 |
| Engine | Splash 1.8.1 (`incoai/tap/splash`) with `incoai/Qwen4-35B-A3B-DFlash2` speculative draft |
| Winner model | `bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` (26.0 GiB on disk) |
| Memory cap | `--max-memory 11G` (leaves ~13 GiB for macOS and desktop apps, measured **9.43 / 11 GiB** on `4x 32K`) |
| Profiles | `256k` (`2x 256K`, `qwen4-m5-pro`) and `swarm` (`4x 32K`, `qwen4-m5-pro-swarm`), `--kv-format nvfp4` |
| Idle behavior | `--idle-release 10m` (unwires memory after 10 min idle, wakes in ~1 to 8 s on demand) |
| Measured speed | **120.8 tok/s** sustained decode, **109.4 tok/s** at 20K context, **2,322 tok/s** 20K prefill, **5/5** suite pass (`4x 32K` fits in **9.43 / 11 GiB**) |
| API & Control | Port `8095` OpenAI API (`--served-model-name qwen4-m5-pro`), port `8096` profile daemon (`POST /switch`), both authenticated with `SPLASH_API_KEY` |

## 1. Install Splash 1.8.1

Install from Homebrew on Apple Silicon (requires arm64 and macOS 26+):

```zsh
brew install incoai/tap/splash
splash --version
```

The binary installs to `/opt/homebrew/bin/splash`.

## 2. Model Selection

Four `Qwen4-35B-A3B` candidates were benchmarked on the 24 GiB M5 Pro with Splash and `incoai/Qwen4-35B-A3B-DFlash2`. Full per-task metrics live in [Benchmarks](../BENCHMARKS.md#apple-silicon-m5-pro-splash-181-24-gib-unified-ram).

| Candidate (disk size) | Avg decode | Sustained decode | 20K decode | 20K prefill | Coding (900 cap) | Suite pass |
|---|---:|---:|---:|---:|---|---|
| **`ThinkingCap-Qwen4-35B-A3B:IQ3_XXS`** (26.0 GiB) | **116.2/s** | **120.8/s** | **109.4/s** | 2,322/s | **Clean stop (716 tok)** | **5/5** |
| `Duckets/Qwen4-35B-A3B-Splash-4bit` MXFP4 (28.4 GiB) | 106.7/s | 109.8/s | 84.2/s | 2,452/s | Overthought (hit 900) | 4/5 |
| `ThinkingCap-Qwen4-35B-A3B:IQ4_XS` (30.0 GiB) | 83.8/s | 82.0/s | 86.8/s | 2,256/s | Truncated (hit 900) | 4/5 |
| `mlx-community/Qwen4-35B-A3B-3bit` Affine (23.5 GiB) | 110.9/s | 87.7/s | 112.9/s | 2,434/s | 0 content (hit 900) | 2/5 |

`bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` won on both speed and accuracy and downloads both the GGUF and `DFlash2` draft weights on first start.

## 3. Memory Cap and Dual-Profile Switching (`11G`, `256k` / `swarm`)

Splash `1.8.1` lowers the unified memory cap from `14G` to **`11G`** so a 24 GiB laptop stays responsive with browsers, terminals, and T3 Code open:

- `--max-memory 11G`: hard ceiling on wired unified memory (measured **9.43 / 11 GiB** on `4x 32K` swarm).
- `~/.config/splash/profile`: single-word file (`256k` or `swarm`) read by `splash-m5-serve.sh` on launch.
  - `256k` (default): `--max-context 256K --max-concurrent-requests 2` (`qwen4-m5-pro`).
  - `swarm`: `--max-context 32K --max-concurrent-requests 4` (`qwen4-m5-pro-swarm`), backing the 16-arm and 20-arm GVS5H batch pools.
- `--kv-format nvfp4 --idle-release 10m --max-cache-disk-writes 50G --default-reasoning-effort low`.

## 4. Bearer Key, Scripts, and Control Daemon (`:8096`)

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

- `switch-splash-m5.sh <256k|swarm>` checks `/status` (no-op if already active), writes `~/.config/splash/profile`, kickstarts the Splash LaunchAgent, and polls `/ready` + `/status` until the requested slot count and context match (~3 to 5 s).
- `splash-m5-control.py` listens on `:8096` (authenticated with `~/.config/splash/api.key`) and exposes `GET /health`, `GET /profile`, and `POST /switch {"profile": "256k" | "swarm"}`. `gateway.py` (`SplashM5Coordinator`) drains in-flight M5 Pro requests to zero before triggering a swap so active streams are never interrupted.

## 5. Run Persistently via LaunchAgents

Install both LaunchAgents from `clients/` after replacing `/Users/<user>/` with your macOS home path:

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

## 6. Wire into Control-Plane `gateway.py`

1. Copy `~/.config/splash/api.key` to `gateway/backend-keys/m5-splash.txt` on the Linux control plane (`chmod 600`).
2. Set `m5_splash_url` in `control-plane/gateway.example.json` (or `GATEWAY_M5_SPLASH_URL`) to `http://<mac-tailnet-ip>:8095`. `gateway.py` derives the `:8096` control URL from the same host automatically and exposes both `qwen4-m5-pro` (`2x 256K`) and `qwen4-m5-pro-swarm` (`4x 32K`).
3. `gvs5h-local` checks macOS free memory (`min_mac_free_pct: 15`) and skips the MacBook automatically if free RAM drops below 15%.

## 7. Benchmark and Caveats

Run the 6-task M5 Pro suite locally with:

```zsh
python3 eval/bench_splash_m5.py
```

Caveats:

- **Cold wake latency:** after 10 minutes idle, `--idle-release 10m` unwires RAM. The first request after idle takes ~1 to 8 s to re-wire before streaming starts.
- **Laptop sleep:** if the MacBook lid closes or sleeps, `/health` stops answering and `gateway.py` / `gvs5h-local` automatically route around the Mac until it wakes.
- **Host header check:** Splash rejects requests whose `Host` header is not in `--allowed-host`. Update `splash-m5-serve.sh` and kickstart the LaunchAgent if your Tailscale IP or hostname changes.
- **No `/v1/decision`:** keep Jev decisions on the PS5 (`PS5LM`) or a `llama-server` worker.
