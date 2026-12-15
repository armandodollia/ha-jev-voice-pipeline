# gvs5h-local

Local multi-machine GVS5H auto orchestrator exposed as an MCP server (`gvs5h-mcp`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), and native T3 Code ACP provider (`gvs5h-acp`) for T3 Code, Claude, Codex, OpenCode, and Hermes.

It runs fresh-context manager/worker loops and tool-calling COW worker sandboxes against your home gateway (RTX 4090 Basalt `0.5.7` + Apple M5 Pro Splash `1.8.1` + RTX 3080 Strata `0.1.75.2` + PS5 `PS5LM` `jev-decision` with 4090 fallback) with deterministic local `verify_cmd` execution, per-role `reasoning_budget_tokens`, `x-session-id` slot spreading, instant cancel/steering (<500 ms), PS5 `tooling_domain` discovery, and resumable batch checkpoints.

## Configuration

Set the gateway URL and API key via environment variables (or edit `presets.json` / point `GVS5H_PRESETS_FILE` to a custom file):

- `GVS5H_GATEWAY_URL` (or `GVS5H_GATEWAY_BASE`): defaults to `default_gateway_base` in `presets.json` (`https://llm-api.your-tailnet.ts.net/v1`)
- `GVS5H_GATEWAY_KEY` or `GVS5H_GATEWAY_KEY_FILE`: defaults to `~/.config/opencode/home-gateway.key`
- `GVS5H_WORKER_TOOLS`: `auto` by default. PS5 `tool_mode` picks `none` (single-shot, unlocks 20-arm `cascade-20` on `<= 20K` char prompts), `python` (`run_python`), or `standard` (6-tool loop) inside an isolated COW sandbox. Set `0`, `standard`, or `python` to force a mode. See [the benchmarks](../docs/benchmarks-programmatic-tools.md)

Install in editable mode:

```bash
pip install -e ./gvs5h-local
```

## Live Gateway Models

- **RTX 4090 (Basalt `0.5.7`):** `qwen4-35b-a3b` (`home`, 2x 512K / 1M ctx, 20m idle unload, cyber cvec `project:12-29`), `qwen4-35b-a3b-swarm` (6x 256K, 10m idle unload), `qwen4-35b-a3b-swarm-32k` (8x 32K, 10m idle unload), `qwen4-35b-a3b-micro` (8x 16K, 10m idle unload), `qwen3.8-flash-next` (125B, 256K ctx, 10m idle unload), plus `-uncensored` refusal-cvec aliases and `qwen4-cleanup`.
- **Apple M5 Pro (Splash `1.8.1`, dual-mode auto-swap via `:8096`):** `qwen4-m5-pro` (2x 256K, 11G cap, 10m idle release) and `qwen4-m5-pro-swarm` (4x 32K, rapid auto-swap on demand).
- **RTX 3080 (Strata `0.1.75.2`, 3-mode auto-swap):** `qwen4-3080` (2x 64K), `qwen4-3080-swarm` (4x 32K), and `qwen4-3080-micro` (8x 16K), all with ThinkingCap Qwen4 35B-A3B `IQ3_XXS`, DFlash2, CPU vision, cyber cvec `project:12-29`, 10m idle unload, and game auto-offload.
- **PS5 (`PS5LM` via control-plane router):** `jev-decision` (4K ctx, `decision_seqs=64`, `/v1/decision` gate with 4090 fallback).

## Modes and Presets (`presets.json`)

### Primary Modes (`auto` and `daily`)

- **`auto` (default):** PS5 smart cluster router with automatic gaming and low-RAM offload.
  - Single tasks (`gvs5h_solve`): routes everyday verified fixes to `home-race`, unverified or `> 64K` tasks to `home-split`, and hard crypto, reverse-engineering, or algorithmic tasks to `apex-cascade` (256K 125B + 4-slot fast race).
  - Batches (`gvs5h_batch`): 3-tier context autoscaling across `cascade-20` (20 arms when PS5 picks `tool_mode=none` or `GVS5H_WORKER_TOOLS=0` is set, and prompt + context `<= 20K` chars), `cascade-16` (16 arms when `<= 56K` chars), and `cascade-8` (8x 256K above `56K` chars).
- **`daily`:** Hermes-safe, PC-friendly mode. Never swaps the 4090 off `home`, caps itself to at most 1 of the 2 `home` slots so Hermes always has a free slot, and pushes parallel exploration to `2x M5 Pro + 2x 3080 (64K)`.

### Explicit Batch and Escalation Presets

- `cascade-20` / `swarm-20`: 20 concurrent arms (`8x 4090 32K + 4x M5 Pro 32K + 8x 3080 16K`) for compact single-shot batches (`tool_mode=none` or `GVS5H_WORKER_TOOLS=0`)
- `cascade-16` / `swarm-16`: 16 concurrent arms (`8x 4090 32K + 4x M5 Pro 32K + 4x 3080 32K`) for `<= 32K`/slot tasks
- `cascade-12` / `swarm-12`: 12 concurrent arms (`6x 4090 256K + 2x M5 Pro 256K + 4x 3080 32K`)
- `cascade-8` / `swarm-8`: 8x 256K arms (`6x 4090 256K + 2x M5 Pro 256K`, `qwen4-3080` cutoff) for `> 32K`/slot tasks
- `apex-cascade` / `apex-single` / `apex-multi` / `apex-het`: 125B `qwen3.8-flash-next` (256K/slot) on 4090 for peak accuracy
- `home-race` / `home-split` / `home-1m` / `home-cascade`: zero-swap pools on 4090 `home` (2x 512K) + M5 Pro + 3080
- `swarm-parallel`: 3 parallel fresh-perspective workers per round on 4090 swarm without weight swaps
- `mbp-only` / `mbp-swarm` / `3080-only` / `3080-swarm` / `3080-micro`: single-machine pools with zero 4090 usage

## CLI Usage

```bash
gvs5h-presets
gvs5h-solve --preset auto --workdir /path/to/repo \
  --task "Implement foo" \
  --output-file src/foo.py \
  --context-file src/bar.py:1-120 \
  --verify-cmd "pytest tests/test_foo.py"
gvs5h-batch tasks.jsonl --preset auto --workdir /path/to/repo --checkpoint progress.jsonl
```

## T3 Code Integration (MCP + Native ACP)

See [../clients/t3-code-gvs5h.example.json](../clients/t3-code-gvs5h.example.json) for registering both `gvs5h-mcp` (MCP server) and `gvs5h-acp` (native T3 Code ACP provider with the 2-mode `auto` / `daily` dropdown, workspace tools, live progress streaming, and instant steering/cancel).

Quick health check:

```bash
gvs5h-acp --check
```

## Agent Skills

Canonical agent skills for `gvs5h-local`, local GPU batch orchestration, hybrid local GPU + cloud shard runs, and REA/Ghidra embedded firmware mapping live at [../skills/](../skills/).

## Running Tests

```bash
python -m unittest discover -s gvs5h-local/tests -v
```
