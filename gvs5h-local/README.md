# gvs5h-local

Local multi-machine GVS5H fresh-context solver exposed as an MCP server (`gvs5h-mcp`) and CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`) for T3 Code, Claude, Codex, OpenCode, and Hermes.

It runs fresh-context manager/worker loops against your home gateway (RTX 4090 Basalt + Apple M5 Pro Splash + RTX 3080 Strata `qwen4-3080` + PS5 `jev-decision` with 4090 fallback) with local `verify_cmd` execution, per-role `reasoning_budget_tokens`, `x-session-id` slot spreading, and resumable batch checkpoints.

## Live Gateway Models

- **RTX 4090 (Basalt `0.5.7`):** `qwen4-35b-a3b` (1M ctx, 2x 512K, cyber cvec), `qwen4-35b-a3b-swarm` (256K ctx, 6x, cyber cvec), `qwen4-35b-a3b-swarm-32k` (32K ctx, 8x, cyber cvec), `qwen3.8-flash-next` (256K ctx, 125B, 1x, cyber cvec), plus `-uncensored` refusal-cvec aliases and `qwen4-cleanup`.
- **Apple M5 Pro (Splash `1.8.1`, 15 GiB cap, 2 profiles via `:8096`, `--idle-release 10m`, `--offline`):** `Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF` (abliterated, DFlash2, text only):
  - `qwen4-m5-pro` (profile `1m`): **1 lane x 1M ctx**, ~117 tok/s. `qwen4-m5-pro-1m`, `-512k`, `-swarm` and `-micro` are names for the same profile, so presets that use them never trigger a swap. The `512x2` profile (2 lanes x 512K) is still available by hand but a second lane only waits on a memory claim.
  - `qwen4-m5-pro-1m` (`1m`): **1x 1M ctx**, 116.7 tok/s.
  - `m5_max_lanes: 1` caps M5 arms in every pool. A second concurrent request waits 14 to 34 s for a Splash memory claim and total throughput doesn't rise (108.8 tok/s with 1 stream, 103.4 with 2), so the extra cluster is better left for a free 4090 or 3080 slot.
- **RTX 3080 (Strata `0.1.75.2`, 3-mode auto-swap):** `qwen4-3080` (64K ctx, 2x), `qwen4-3080-swarm` (32K ctx, 4x), `qwen4-3080-micro` (16K ctx, 8x) — ThinkingCap Qwen4 35B-A3B `IQ3_XXS`, cyber cvec `project:12-29`, DFlash2, CPU vision (`gemma-3080` kept as legacy alias).
- **PS5 (`PS5LM` via HomeRouter):** `jev-decision` (4K ctx, `/v1/decision` gate with 4090 fallback).

## Presets (`presets.json`)

Edit `presets.json` (or point `GVS5H_PRESETS_FILE` to a custom file) to tune routes, token budgets, or default presets without reinstalling.

**One shared copy on the control plane.** The control-plane gateway serves its `presets.json` at `GET /v1/gvs5h/presets` (same API key as chat). Every machine running `gvs5h-local` loads that copy, caches it for 60 s in memory and in `~/.cache/gvs5h-local/presets.json`, and keeps its own `default_preset`, `default_gateway_base` and `default_gateway_key_file`. If the gateway can't be reached it uses the cached copy, then its local `presets.json`, and retries after 5 minutes. Offline mode (`GVS5H_OFFLINE` / `GVS5H_DIRECT_SPLASH`), `GVS5H_PRESETS_URL=off`, `"remote_presets": false` or an explicit `GVS5H_PRESETS_FILE` skip the shared copy. The `auto_batch` block in `presets.json` holds the auto batch routing table (size cutoffs and preset per tier), so slot counts and preset names change in one place.

**Slow-slot handoff.** In `cascade_pool` batches that have both 4090 and 3080/M5 slots, a 3080 or M5 arm whose fast attempt fails hands the task to the next free 4090 slot (which skips straight to the heavy single-shot with the failed verify output) and takes its next task. The result records `escalated_from` and the combined tokens and time. Before this, the 4090 retry ran inside the slow slot's thread and left that GPU idle.

- `cascade-fast-22` (default for verified compact batches): 22x 4090 32K + 1x M5 Pro + 8x 3080 16K (31 arms), `fast_effort: minimal`, no gate model. Auto-selected when the batch has a `verify_cmd`, tools are off and prompt + context <= 20K chars. 22 matches Basalt's `max-running` (see the [slot count sweep](../docs/BENCHMARKS.md#4090-slot-count-sweep)).
- `cascade-32`: same pool at `medium` effort with the PS5 `jev-decision` gate, auto-selected for unverified compact batches.
- `cascade-28-32k`: 22x 4090 32K + 1x M5 Pro + 4x 3080 32K (27 arms), auto-selected up to 56K chars or when worker tools are on.
- Managers (`primary_plan` and `primary_manage`) run at `xhigh` in every preset (`mgr_effort`, think/max budgets `[10240, 16384]` for plan and `[8192, 12288]` for manage). In `apex-het`, `mgr_effort` covers both manager roles while `plan_effort` still sets ideation and finalize.
- The M5 appears at most once in any pool. The solver also trims extra M5 entries from every pool (batch, fast race and worker) to Splash's live safe lane count, or `m5_max_lanes` when that is unknown.
- `m5_max_lanes: 1` caps M5 Pro lanes in every pool (a second request only waits for a Splash memory claim), and arms still running on the 3080 or M5 at the wave tail are escalated to the 4090.
- `cascade-28` / `swarm-28` / `cascade-24` / `swarm-24`: older 16x 4090 pools, kept for scripts that name them.
- `cascade-20` / `swarm-20`: 8x 4090 32K + 1x M5 Pro + 8x 3080 16K (17 concurrent arms, legacy)
- `cascade-16` / `swarm-16`: 8x 4090 32K + 1x M5 Pro + 4x 3080 32K (13 concurrent arms)
- `swarm-12` / `cascade-12` (legacy 12-slot): 6x 4090 256K + 1x M5 Pro + 4x 3080 32K
- `swarm-8` / `cascade-8`: 6x 4090 256K + 1x M5 Pro (7 workers at 256K/slot; omits 3080 primary workers, still uses `qwen4-3080` for cutoffs)
- `swarm-parallel`: 3x parallel fresh-perspective workers per round on 4090 swarm (256K/slot) + `qwen4-3080` cutoff
- `apex-single` / `apex-multi` / `apex-cascade` / `apex-het`: 125B `qwen3.8-flash-next` (256K/slot) on 4090 for peak accuracy (+ `qwen4-3080` cutoff). With `heavy_in_fast_race: true` (on for `apex-cascade`), the 125B single-shot runs at high effort as a fifth branch of the fast race instead of waiting for the 4 fast slots to fail, and the first answer that passes `verify_cmd` wins. If the 4090 is down, the old fast race -> single-shot -> multiagent order applies.
- `daily` / `home-race` / `home-split` / `home-1m` / `home-cascade`: zero-swap daily drivers on 4090 `home` (2x 512K) + 1x M5 Pro + 2x 3080 (64K)
- `mbp-1m` (1x up to 1M + vision) / `mbp-only` (2x 256K) / `mbp-swarm` (4x 64K) / `mbp-micro` (5x 32K) / `3080-only` (2x 64K) / `3080-swarm` (4x 32K) / `3080-micro` (8x 16K): standalone zero-4090 pools

## Offline / Away-from-Home Mode (Direct Local Splash)

When your MacBook Pro is away from home and the home gateway is unreachable (or when `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1` is set), `gvs5h-local` and `gvs5h-acp` automatically fall back to local Splash on `http://127.0.0.1:8095/v1` and the local profile controller on `http://127.0.0.1:8096/switch`, short-circuiting PS5 `jev-decision` with zero timeout stalls. Prompts above 240K chars or containing images automatically switch Splash to `1m` (`qwen4-m5-pro-1m`, full 1M context + vision ON).

## CLI usage

```bash
gvs5h-presets
gvs5h-solve --preset swarm-12 --workdir /path/to/repo \
  --task "Implement foo" \
  --output-file src/foo.py \
  --context-file src/bar.py:1-120 \
  --verify-cmd "pytest tests/test_foo.py"
gvs5h-batch tasks.jsonl --preset swarm-12 --workdir /path/to/repo --checkpoint progress.jsonl
```

## T3 Code Native ACP Provider (`gvs5h-acp`)

`gvs5h-acp` (`python -m gvs5h_local.acp_bridge`) exposes the local 4-machine GVS5H Apex/Swarm orchestrator directly as a native T3 Code `acpRegistry` provider (`GVS5H Local (Apex / Swarm)`) with zero cloud models.

- **Default preset:** `auto` (PS5 smart cluster router across 4090, M5 Pro, and 3080, with `daily` as the Hermes-safe zero-swap option and automatic offline fallback to local M5 Pro Splash when away from home).
- **Zero-swap outer orchestrator:** automatically pairs each preset with its matching primary model (`apex-*` -> `qwen3.8-flash-next`, `swarm-*`/`cascade-*` -> `qwen4-35b-a3b-swarm`, `home-*` -> `qwen4-35b-a3b`, `mbp-1m` -> `qwen4-m5-pro-1m`, `mbp-only` -> `qwen4-m5-pro`, `mbp-swarm` -> `qwen4-m5-pro-swarm`, `mbp-micro` -> `qwen4-m5-pro-micro`, `3080-only` -> `qwen4-3080`).
- **Workspace tools + vision + live streaming:** `list_files`, `search_text`, `read_file`, `run_command`, `cluster_status`, `ps5lm_watch` (pause, resume or check the control plane's PS5LM auto-restart, for example before gaming on the PS5. Set `GVS5H_PS5LM_WATCH_SSH` and `GVS5H_PS5LM_WATCH_CMD` when the bridge doesn't run on the control plane), `triage_task`, `gvs5h_solve`, `gvs5h_batch`, and native ACP image prompt blocks (`promptCapabilities.image = true`), with live solver progress streamed to ACP thought/tool updates and sessions persisted under `~/.local/state/gvs5h-local/acp_sessions/`.

Quick health check:

```bash
gvs5h-acp --check
```
