# Strata-HotRod (Low RAM / Low VRAM, Linux)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md) · [basalt_ada](basalt-ada.md) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md)

[Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod) is a Strata fork built for smaller machines. It spreads MoE experts across three tiers (**VRAM -> RAM -> NVMe**) and uses a learned look-ahead predictor to pre-fetch upcoming experts from the SSD. Its main target is running the 78 GB IQ3_S build of Qwen3.8-Flash-Next on **an RTX 3060 12 GB with 30 GB of RAM**. Pick it when you have <= 12 to 16 GB of VRAM or under 64 GB of RAM on a Linux box.

> **Linux only, and untested with this kit.** HotRod is tested by its author on Rocky Linux 9, CUDA 13, gcc-toolset-13, Python >= 3.10, RTX 3060 12 GB, 30 GB RAM, and a PCIe 3.0 NVMe. Because this kit's supervisor is Windows-only, HotRod runs as a **remote backend** on a Linux machine behind `gateway.py`.

| Setting | Value |
|---|---|
| GPU | NVIDIA, tested by author on RTX 3060 12 GB (sm_86) |
| OS | Rocky Linux 9 (tested by author). Not Windows |
| RAM | 30 GB tested (setup warns it wants 64 GB for IQ3_S, naming the model confirms) |
| Disk | NVMe with **~137 GB free** for IQ3_S in low-RAM mode (84 GB download, 50 GB expert copy, MTP layer) |
| Toolchain | Current NVIDIA driver, CUDA 13 toolkit, `gcc-toolset-13`, `git`, Python 3.10+ with venv |
| Speed (**their hardware**, RTX 3060 12 GB, 30 GB RAM, Rocky 9) | IQ3_S at 131K: 50 to 70 tok/s on short answers (code 52 to 55, reasoning 66 to 71). At 262K: 8.5K prompt in 16.9 s then 52 to 54 tok/s, 45K prompt in 67 to 68 s then 38 to 41 tok/s, next turn in 0.4 to 0.5 s then 34 to 45 tok/s. UD-Q4_K_XL (111 GB): 15 to 25 tok/s cold |
| Context | 131K tested widely, 262K fits (longest prompt served: 114K) |
| API | OpenAI-compatible, `serve/server.py --engine strata --config <json> --port <port> [--host 0.0.0.0] [--api-key KEY]`, `/v1/chat/completions`, `/v1/models`, `/health`, `/props`. One request at a time |

Other models live on separate branches: **DeepSeek-V4.1-Flash** on [`upstream-dsv41`](https://github.com/sangharshadhyeta/Strata-HotRod/tree/upstream-dsv41) (~345 GB free NVMe, 7.5 to 8 tok/s on their 3060) and **Edge0-145B** on [`hotrod-edge0`](https://github.com/sangharshadhyeta/Strata-HotRod/tree/hotrod-edge0) (16 to 18 tok/s). Everything below covers Qwen3.8-Flash-Next on `main`.

## 1. Install (on the Linux Machine)

```bash
sudo dnf install -y git gcc-toolset-13
git clone https://github.com/sangharshadhyeta/Strata-HotRod.git
cd Strata-HotRod
scl enable gcc-toolset-13 -- ./setup.sh --model IQ3_S --context 131072 --build --yes --no-start
```

- `--build` compiles HotRod's engine instead of downloading upstream Strata.
- `--models-dir /path/on/nvme` places model files on a specific NVMe mount. For 262K, add `--max-context 262144` to the config's `args`.
- Setup also downloads the trained look-ahead predictor (5.4 MB, SHA-256 checked) into `data/`.
- Update later with `scl enable gcc-toolset-13 -- ./update.sh --build`.
- The first hour is slower while the engine profiles VRAM reserve, RAM tier, and expert placement.

## 2. Model

`setup.sh --model IQ3_S` pulls ISTA-DASLab's IQ3_S (78 GB, the primary tested build). Unsloth's UD-Q4_K_XL (111 GB) also runs at 15 to 25 tok/s. Swift 1.5, IQ3_XXS, IQ2_XS, Q2_0, and Coder are untested by HotRod.

## 3. HotRod Config

Setup writes `strata-iq3_s.json`. Merge the keys from [`engines/hotrod/config-additions.example.json`](../../engines/hotrod/config-additions.example.json) at the top level: `"aliases": ["home"]`, `"reasoning_effort": "none"`, and optionally `"idle_unload_s"` to free VRAM when idle.

## 4. Run It

[`engines/hotrod/run-hotrod.example.sh`](../../engines/hotrod/run-hotrod.example.sh) wraps HotRod's `systemd-run` scope (`MemoryMax` at 94% of RAM, swap disabled) and reads the key from a file via `STRATA_API_KEY`:

```bash
systemd-run --scope -p MemoryMax=$(awk '/MemTotal/ {printf "%dK", $2 * 0.94}' /proc/meminfo) -p MemorySwapMax=0 \
  .venv/bin/python serve/server.py --engine strata --config strata-iq3_s.json \
  --port 8095 --host 0.0.0.0 --api-key YOUR_KEY
```

It prints `ready: http://127.0.0.1:8095/v1` when loaded. Always set an API key with `--host 0.0.0.0` (generate with `openssl rand -base64 32` and keep it out of git), and reach the box over LAN or Tailscale only.

## 5. Point the Kit's Gateway at It

On the Windows PC in `config.json`:

```json
"strata": { "engine": "hotrod" },
"gateway": { "enabled": true, "models": [
  { "id": "swift-hotrod-remote", "name": "Qwen3.8 Flash-Next (HotRod box)", "kind": "chat",
    "url": "http://<linux-box>:8095", "backendKeyFile": "backend-keys\\hotrod.txt",
    "healthCheck": true, "whenDown": "hold", "ctx": 131072 }
] }
```

- `url`: the Linux box's LAN address or Tailscale MagicDNS name (`http://<linux-box>.<your-tailnet>.ts.net:8095`).
- `backendKeyFile`: git-ignored file under `backend-keys\` holding the key HotRod started with (re-read on every call).
- `healthCheck: true` with **no `requireTier`**: counts as up whenever `/health` returns 200.
- Set `ctx` to match `--max-context`, and set `backendModel` if you did not add `"aliases": ["home"]`.
- `strata.engine = "hotrod"` skips the local `HomeLLM Strata` task. Remove the external `strata` tier from `llm.tiers` so local tiers (Gemma / 4B / Whisper) work as usual.
- Clients connect through the gateway as normal ([README > Model Gateway](../../README.md#6-model-gateway)).

## Gaming and Unloading

The Windows supervisor only controls the Windows GPU. It cannot unload a remote HotRod box, and does not need to when the Linux box has its own GPU. If you also game on the Linux machine, stop the server manually or configure `idle_unload_s` / `--idle-unload` with `--min-free-vram-mib`. While the box is down, the gateway holds or fails requests per `whenDown`.

## Windows Host? (Untested)

HotRod does not support native Windows. Two untested paths exist:

- **Dual boot** Linux on the same PC (either a Windows gaming PC or a HotRod server at a time).
- **WSL2** with NVIDIA WSL CUDA and CUDA 13 for WSL. Store model files on WSL's native ext4 disk (under `~/`), never under `/mnt/c` (the Windows filesystem bridge bottlenecks NVMe expert streaming). Check `.wslconfig` memory limits and enable systemd for `systemd-run`. Point the gateway at `http://127.0.0.1:8095` and keep local Windows supervisor tiers off or small since WSL VRAM counts as another program.

## Caveats

- Serves one request at a time (concurrent requests queue).
- The first turn of a chat waits on SSD reads, while follow-ups reuse warm experts.
- Learned files in `data/` are machine-specific (delete all but `predictor-<id>.bin` when moving an install).
- No `/v1/decision`: keep Jev decisions on the PS5 or a worker ([README > Jev decisions on PS5 or a worker](../../README.md#jev-decisions-on-ps5-or-a-worker)).
