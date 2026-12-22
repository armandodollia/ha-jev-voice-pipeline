# gvs5h-local

Local multi-machine GVS5H fresh-context solver exposed as an MCP server (`gvs5h-mcp`), T3 Code ACP provider (`gvs5h-acp`), and CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`) for T3 Code, Claude, Codex, OpenCode, and Hermes.

It runs fresh-context manager/worker loops, parallel adversarial test boards, and high-throughput batch pools across your home gateway (RTX 4090 Basalt + Apple M5 Pro Splash + RTX 3080 Strata + PS5 `jev-decision` with 4090 fallback) with local `verify_cmd` execution, per-role `reasoning_budget_tokens`, `x-session-id` slot spreading, and resumable batch checkpoints.

## Live Gateway Models

- **RTX 4090 (CachyOS Linux, Basalt v0.10.0, CUDA 13.5, +700 MHz VRAM OC, `O_DIRECT`/`io_uring`, `idle-sleep`):** `qwen4-35b-a3b` (`home`, `CodeAgent-v3-BF16-MTP`, 1M elastic KV, 22x `max-running`, vision dynamic, **247 t/s** decode), `qwen4-35b-a3b-swarm` (256K, 6x), `qwen4-35b-a3b-swarm-32k` (32K, 22x), `qwen4-35b-a3b-micro` (16K), `muse-glimmer-1.5` (`Muse-Glimmer-1.5-30B-Heretic-NVFP4`, 8x 512K / auto-1M via `muse-glimmer-1.5-1m`, `nvfp4` KV, DFlash-2 `spec: 16`, vision + FFmpeg 9 video, **104.6 t/s conv / 383.6 t/s struct** 1-slot, **219 t/s** 8-slot), `muse-glimmer-1.5-swarm` (22x 64K, `fp8` KV, `spec: 0`, **291.9 t/s** agg), `mistral5-nano` (`Mistral-5-Nano-Uncensored-MXFP4`, 95B-A7B, 512K fast default / auto-1M via `mistral5-nano-1m` >420K tokens, 1x `max-running`, **151 t/s conv / 301 t/s struct** warm), `mistral5-nano-vision` (256K, 1x, on-demand Pixtral), `deepseek-v4.1-flash` (`DeepSeek-V4.1-Flash-1214-Uncensored-UD-IQ1_M`, 763B MoE, 1M ctx, 1x, `fp8` KV, DSpark `spec: 3`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, **40.1 t/s conv / 123 t/s struct** warm), plus `qwen4-cleanup`.
- **Apple M5 Pro (Splash, 15 GiB cap, `m5_max_lanes: 1`):** `qwen4-m5-pro` / `qwen4-m5-pro-1m` (1 lane x 1M ctx, ~117 tok/s, text + vision in `1m` profile).
- **RTX 3080 (64 GB RAM, Strata `v0.2.37` on Gen4 SN850X, 5-mode auto-swap):** `qwen4-3080-256k` (256K ctx, 1x), `qwen4-3080` (64K ctx, 2x, **162 t/s** decode on `strata-q4-lite 0.1.89`), `qwen4-3080-swarm` (32K ctx, 4x), `qwen4-3080-micro` (16K ctx, 8x), plus **`mistral5-3080`** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Ultra.strata` + CPU Pixtral vision, `1x 256K`, `~37-44 t/s` decode, zero SSD spill on 64 GB RAM).
- **PS5 (`PS5LM` via HomeRouter):** `jev-decision` (4K ctx, `/v1/decision` router, live ACP progress watchdog, board coach, test-board config/triage, and winner selection).

## Clean Preset Roster (`presets.json`)

The control-plane gateway serves its shared `presets.json` at `GET /v1/gvs5h/presets`. Every client loads that copy, caches it for 60s, and keeps its own `default_preset` (`auto` on Mac, `daily` on Steam Deck), `default_gateway_base`, and `default_gateway_key_file`.

### Primary Modes (`auto`, `daily`, and `gvs5h-overnight`)

- **`auto` (default on Mac):** PS5 `jev-decision` classifies each request and picks the best preset automatically:
  - Simple verified code: `home-race` (2x 4090 `home` + M5 + 2x 3080 64K race, falls back to `gvs5h-qwen4-256k-board`)
  - Multi-step 35B verified: `apex-multi` (4090 `home` 1M fast GVS5H)
  - Zero-swap 35B fallback board (>180K chars): `gvs5h-qwen4-256k-board` (4090 35B 1M slot 1 GVS5H + >=256K 3-peer test board: 4090 slot 2 + M5 1M + 3080 256K)
  - Warm 32K swarm single task: `swarm-board-32k` (2x 4090 32K + 1x 3080 32K)
  - Mid-tier 30B dense (Muse Glimmer 1.5 Heretic NVFP4, 8x 512K / auto-1M, vision+video, 3.1x fewer output tokens than Qwen4): `glimmer-solo` (verified single-task, auto-escalates to `gvs5h-glimmer-board`), `gvs5h-glimmer-board` (4090 Glimmer lead + cross-family 3-peer board: 4090 slot 2 + M5 1M + 3080 256K), `cascade-glimmer-8` (8x 512K wave-2 hard-queue batch, 219 t/s agg), `cascade-glimmer-22` (22x 64K fp8 swarm, 291.9 t/s agg)
  - Strongest overall & 1M long-context (frontier 95B Mistral 5 Nano, 512K fast / auto-1M ctx): `nano-solo` (verified tasks up to 1M ctx, 76/76 Suite 4, auto-escalates to `gvs5h-nano-swarm32k` <=120K or `gvs5h-nano-board` >120K on verify fail), `gvs5h-nano-board` (strongest long-context configuration: 4090 Mistral 5 Nano 95B GVS5H + M5 1M + 3080 256K test board), or `gvs5h-nano-swarm32k` (<=120K chars: 4090 Mistral 5 Nano GVS5H + PS5 5-peer 32K test swarm, verified 80/80 Suite 6)
  - Explicit sequential white-box audit: `gvs5h-nano-audit` (1-slot 4090 Mistral 5 Nano 1M Coder + 5-peer 32K fuzzing swarm + sequential Mistral 5 Nano White-Box Adversarial Auditor before Round 2)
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
- **`gvs5h-overnight` (explicit overnight deep-work mode, max context on every machine):**
  - Lead / manager / worker / sequential white-box auditor: `deepseek-v4.1-flash` on RTX 4090 (`1M` ctx, 2-rd `xhigh` GVS5H + sequential `high` 32K white-box audit before Round 2, `max_tokens: 40960`)
  - Max-context Qwen4 helper subagents: `qwen4-m5-pro` (`1M` ctx on Apple M5 Pro) + `qwen4-3080-256k` (`256K` ctx on RTX 3080) handle parallel `swarm_explore`, test boards, cutoff summaries, and session compaction without downgrading either machine's context profile, plus PS5 `jev-decision` (`4K` ctx) for triage and progress watchdog
- **4090 Gaming / Offline Auto-Offload & Standalone Zero-4090 Pools:**
  - `gvs5h-offload` (M5 1M GVS5H + size-tiered 3080 test board: 4x 32K / 2x 64K / 1x 256K)
  - `gvs5h-offload-nano` (64 GB 3080 `mistral5-3080` 95B 256K GVS5H + M5 1M adversarial test peer), `nano-3080-solo` (3080 standalone 95B)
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

### Harness Guardrails and KV-Cache Optimizations

- **PS5 `jev-decision` progress watchdog & worker stall guard (no hardcoded round cap):** `GVS5H_ACP_MAX_ROUNDS` defaults to `0` (unlimited rounds while making real progress). Both `_handle_prompt` and `worker_agent.run_tool_worker` track exact `(call, output)` no-op duplicate pairs (never false-triggering when different commands return identical output or when checks re-run with new output) and reset their seen-pair state after workspace mutations or any passing solve. They also track parameter-normalized `tool_template_signature()` streaks (`template_streak`) so consecutive near-identical `run_command`/`read_file`/`run_python` sweeps differing only by numeric or hex literals emit an inline `[harness:batch]` hint at streak 6 (and every 4 rounds after) urging the model to batch the sweep into one loop instead of stepping one LLM round at a time. `_handle_prompt` also tracks non-solve inspection rounds (`inspect_since_solve`), repeated unfulfilled solver-dispatch announcements (`deferred_solves`), and `inspected_files` (carried across compactions so the orchestrator passes `context_files` to `gvs5h_solve` instead of re-reading files in circles). It calls `evaluate_turn_progress_ps5()` (`~0.2s`, strict enum `continue` / `nudge_synthesize` / `force_wrap`, deterministic offline fallback) on genuine stagnation (`dup>=3` or `stall>=2`, `tmpl>=10`, `exp>=4`, `inspect_since_solve>=8` on coding turns, `deferred_solves>=2`, `failed_solves>=2`, `fail>=4`) or periodically from round 14 onward (every 8 rounds), always nudging at least once before `force_wrap`. A 1-shot mid-turn narration guard also auto-continues if the model emits a short "I'll now..." status line without a tool call.
- **Basalt KV prefix cache, PS5 direct-to-solver kickoff, 3080 orchestration & live 750K Mistral solver:**
  - PS5 `jev-decision` (`gemma-4-E4B`) emits a `direct_solve` flag during turn triage (`GVS5H_DIRECT_SOLVE_KICKOFF=1`). On actionable coding/debugging/RE turns targeting a live Mistral preset, `_handle_prompt` skips the outer orchestrator chat turn and dispatches straight to the persistent live `750K` 4090 Mistral solver, keeping all RTX 3080 arms and M5 Pro free for actual work. Pure Q&A, research, `swarm_explore`, and batch prompts stay on the outer orchestrator.
  - When an outer orchestrator turn is needed on heavy `mistral5-nano` (`apex`) sessions, it runs on an RTX 3080 Qwen4 arm (`qwen4-3080-256k` for `gvs5h-nano-board`, `qwen4-3080-swarm` for `gvs5h-nano-swarm32k`/`gvs5h-nano-audit`, `qwen4-3080` for `nano-solo`, falling back to `qwen4-m5-pro` if the 3080 is offline) so the single-slot RTX 4090 stays dedicated to `mistral5-nano` with zero orchestrator KV eviction.
  - Across `gvs5h_solve` turns in the same ACP session, the `mistral5-nano` coding worker runs as a persistent live conversation (`<sid>.solver.json`) with a byte-identical system prompt and pinned session ID so Basalt's 4090 KV prefix stays warm across turns and only resets once context reaches `750K` tokens (`GVS5H_LIVE_SOLVER_MAX_TOKENS`, default `750000`).
  - Context-scaled compaction triggers at `750K` tokens (`GVS5H_1M_COMPACT_TOKENS`) for `>=512K` models (`deepseek-v4.1-flash`, `mistral5-nano`, `qwen4-35b-a3b`, `qwen4-m5-pro`) with `tail_keep=24`, `180K` for `>=256K` (`tail_keep=16`), and up to `46K` for smaller models, shrinking the kept tail below `55%` of trigger with a 6-message middle guard. Every real human user directive/correction is pinned verbatim across repeated compactions (and explicit session constraints are forwarded into `gvs5h_solve` worker prompts) so mid-thread "do not" constraints are never summarized away or overridden by docs on disk.
  - System prompts stay static across turns for a given `(cwd, preset, model)` by attaching volatile per-turn routing notes onto the user turn and stripping repeated identical `<t3_code_instructions>` blocks from the later turn rather than mutating turn 1.
  - `x-llm-flow-id` stays constant across all rounds of a session or worker arm (and includes `session_suffix` for parallel solver arms so Basalt spreads arms across slots), while per-round labels go in `x-client-request-id`.
- **Worker sandbox recursion guard:** `worker_agent` sets `GVS5H_IN_WORKER_SANDBOX=1` in every sandbox subprocess and blocks nested `gvs5h-solve` / `gvs5h-batch` / `gvs5h-acp` calls at the command, CLI, and Python API layers so a worker can never steal its parent's GPU slot or write outside its copy-on-write sandbox.
- **Compact LLM tool wire format & artifact access:** tool results sent to models across ACP, `swarm_explore`, and `worker_agent` use a 1-line `k=v` header plus raw unescaped newline-delimited body (with minified JSON fallback), eliminating JSON newline/quote escaping overhead and cutting `cluster_status` in `auto`/`daily` mode by ~98% (`6.2 KB -> ~120 B`) while preserving full structured `rawOutput` for T3 Code UI. Failed `gvs5h_solve` / `gvs5h_batch` headers retain `art=<artifact_dir>`, and `read_file` permits explicit reads inside `DEFAULT_ARTIFACT_ROOT` so the orchestrator can inspect `best_candidate/` and `notes.md` directly.
- **Splash single-lane gating in `swarm_explore`:** scouts draw from a dynamic slot queue gated by an `m5_max_lanes` semaphore so M5 Pro (`1` lane) is never oversubscribed alongside 2x RTX 3080 slots.
