# gvs5h-local

Local multi-machine GVS5H fresh-context solver exposed as an MCP server (`gvs5h-mcp`), T3 Code ACP provider (`gvs5h-acp`), and CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`) for T3 Code, Claude, Codex, OpenCode, and Hermes.

It runs fresh-context manager/worker loops, parallel adversarial test boards, and high-throughput batch pools across your home gateway (RTX 4090 Basalt + Apple M5 Pro Splash + RTX 3080 Strata + PS5 `jev-decision` with 4090 fallback) with local `verify_cmd` execution, per-role `reasoning_budget_tokens`, `x-session-id` slot spreading, and resumable batch checkpoints.

![GVS5H 4-Machine Local Cluster Complete Benchmark Report](../docs/assets/gvs5h-complete-cluster-benchmarks.png)

See [`docs/SWARM_BENCHMARKS.md`](../docs/SWARM_BENCHMARKS.md) for the full 8-campaign benchmark write-up and [`eval/swarm_board/README.md`](../eval/swarm_board/README.md) for the runnable SwarmBoard suites.

## Live Gateway Models

- **RTX 4090 (Basalt 0.7.3):** one unified `home` entry (`CodeAgent-v3-BF16-MTP`, `max-running: 22`, up to 1M ctx, already abliterated) serving `qwen4-35b-a3b`, `qwen4-35b-a3b-swarm`, `qwen4-35b-a3b-swarm-32k`, `qwen4-35b-a3b-micro`, and `qwen4-cleanup`, plus on-demand Swift 1.5 125B (`qwen3.8-flash-next` 1x 256K, `-uncensored`, and `qwen3.8-flash-next-2x128k` 2x 128K, cyber cvec).
- **Apple M5 Pro (Splash 1.8.1, `15G` cap, `--kv-format nvfp4`, `m5_max_lanes: 1`):** `CodeAgent-v3` `IQ3_XXS` running `1m` (`1x 1M`, 116.7 tok/s peak, 93.8 live median) for every M5 name (`qwen4-m5-pro`, `-1m`, `-512k`, `-swarm`, `-micro`), governed by Splash's memory governor (`512x2` manual only via `:8096`).
- **RTX 3080 (Strata, 4-mode auto-swap):** `qwen4-3080-256k` (256K ctx, 1x), `qwen4-3080` (64K ctx, 2x), `qwen4-3080-swarm` (32K ctx, 4x), `qwen4-3080-micro` (16K ctx, 8x).
- **PS5 (`PS5LM` via HomeRouter):** `jev-decision` (4K ctx, `/v1/decision` router, board coach, test-board config/triage, and winner selection).

## Clean Preset Roster (`presets.json`)

The control-plane gateway serves its shared `presets.json` at `GET /v1/gvs5h/presets`. Every client loads that copy, caches it for 60s, and keeps its own `default_preset` (`auto` on Mac, `daily` on Steam Deck), `default_gateway_base`, and `default_gateway_key_file`.

### Primary Modes (`auto` and `daily`)

- **`auto` (default on Mac):** PS5 `jev-decision` classifies each request and picks the best preset automatically:
  - Simple verified code: `home-race` (2x 4090 `home` + M5 + 2x 3080 64K race, falls back to `gvs5h-qwen4-256k-board`)
  - Multi-step 35B verified: `apex-multi` (4090 `home` 1M fast GVS5H)
  - Weak-verify / long-context 35B (>180K chars): `gvs5h-qwen4-256k-board` (4090 1M slot 1 GVS5H + >=256K 3-peer test board: 4090 slot 2 + M5 1M + 3080 256K)
  - Warm 32K swarm single task: `swarm-board-32k` (2x 4090 32K + 1x 3080 32K)
  - Hard reasoning / 125B (strong verify): `swift-solo` (4090 Swift 1.5 125B 256K `xhigh`, auto-escalates to `gvs5h-swift-swarm32k` on verify fail)
  - Hard reasoning / 125B (weak verify or board): `gvs5h-swift-swarm32k` (<=120K chars: 4090 Swift 1.5 GVS5H + PS5 5-peer 32K test swarm) or `gvs5h-swift-board` (>120K chars: M5 1M + 3080 256K test board)
  - Explicit `2x128k`: `swift-2x128k-board` (2x 4090 Swift 1.5 128K leads + M5 1M & 3080 256K adversarial testers, `lead_only_winners: true`)
  - Bulk batches (`auto_batch`, with slow-slot handoff and wave-tail 4090 escalation):
    - `cascade-fast-22`: 31 arms (22x 4090 32K + 1x M5 + 8x 3080 16K), `minimal`, no gate (verified, tools off, <=20K chars)
    - `cascade-32`: 31 arms, PS5 gate, `medium` (unverified, tools off, <=20K chars)
    - `cascade-28-32k`: 27 arms (22x 4090 32K + 1x M5 + 4x 3080 32K), PS5 gate (<=56K chars or tools on)
    - `cascade-8`: 7 arms (6x 4090 256K + 1x M5), PS5 gate (>56K chars)
- **`daily` (default on Steam Deck, Hermes-safe, zero 4090 swap, max 1 of 2 `home` slots):**
  - Simple verified: `daily-race`
  - Multi-step / hard reasoning: `gvs5h-daily` (<=180K chars: 1x 4090 `home` GVS5H + M5 + 2x 3080 64K test board) or `gvs5h-daily-256k` (>180K chars: M5 + 3080 256K test board)
  - Explicit peer board: `daily-board`
  - Bulk batch: `daily` (4 arms: 1x 4090 `home` + M5 + 2x 3080 64K)
- **4090 Gaming / Offline Auto-Offload & Standalone Zero-4090 Pools:**
  - `gvs5h-offload` (M5 1M GVS5H + size-tiered 3080 test board: 4x 32K / 2x 64K / 1x 256K)
  - `offload-batch-16k` (9 arms: M5 + 8x 3080 16K), `offload-batch-32k` (5 arms: M5 + 4x 3080 32K)
  - `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board)
  - `mbp-1m` (1x M5 Pro 1M standalone / away-from-home offline direct Splash)

## Offline / Away-from-Home Mode (Direct Local Splash)

When your MacBook Pro is away from home and the home gateway is unreachable (or when `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1` is set), `gvs5h-local` and `gvs5h-acp` automatically fall back to local Splash on `http://127.0.0.1:8095/v1` and `:8096/switch` (`mbp-1m`), short-circuiting PS5 `jev-decision` with zero timeout stalls.

## CLI usage

```bash
gvs5h-presets
gvs5h-solve --preset auto --workdir /path/to/repo \
  --task "Implement foo" \
  --output-file src/foo.py \
  --context-file src/bar.py:1-120 \
  --verify-cmd "pytest tests/test_foo.py"
gvs5h-batch tasks.jsonl --preset auto --workdir /path/to/repo --checkpoint progress.jsonl
```

## T3 Code Native ACP Provider (`gvs5h-acp`)

`gvs5h-acp` (`python -m gvs5h_local.acp_bridge`) exposes the local 4-machine GVS5H orchestrator directly as a native T3 Code `acpRegistry` provider (`GVS5H Local (Apex / Swarm)`) with zero cloud models.

```bash
gvs5h-acp --check
```
