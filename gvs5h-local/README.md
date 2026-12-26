# gvs5h-local

The solver asks a model to write code, runs your check and can retry with the failure output. Use it from the command line, as an MCP server (`gvs5h-mcp`) or in T3 Code (`gvs5h-acp`).

> **Before you run the solver**
>
> The CLI, MCP server and ACP bridge can run model-written code with your account's permissions on the machine running the solver. This applies even if the model runs on another computer. There's no container or OS sandbox. Use a VM, a container or a separate user without access to your personal files or credentials.

Tool workers start in temporary copies of the workspace. Their shell and Python commands inherit the solver's environment with some changes for the working directory and Python paths. They can still access files outside the copy and read environment variables. Worker commands default to 60 seconds (up to 240). The CLI's `--timeout` defaults to 120 seconds per verification command.

## Connect to the gateway

For a first run, follow the [one-machine quick start](../gvs5h-router/README.md#quick-start-on-one-machine). If you already have a gateway, run these commands from the repo root in a Python 3.11 or newer virtual environment. Set the URL and key file to match your gateway.

```bash
pip install -e ./gvs5h-local
export GVS5H_GATEWAY_BASE=http://127.0.0.1:8090/v1
export GVS5H_GATEWAY_KEY_FILE="$PWD/scripts/secrets/gateway-key.txt"
gvs5h-presets
```

Use the gateway API key for clients. Keep `cluster.key` for the agents on the model servers. Pass the same environment variables to the process that starts MCP or ACP.

### Gateways with only added machines

With `"only_added_machines": true`, the gateway builds its catalog and presets from the models it finds. Check for `Gateway: OK` and your `model@machine` names in `gvs5h-presets`. Cached presets can also say `source=remote` during an outage. The [solver](gvs5h_local/served.py) recognizes `"generated_by": "gvs5h-router"` in the response from `GET /v1/gvs5h/presets`.

- `auto` and `daily` both select `solo` for one task and `batch` for a batch. `solo` uses one lead model and retries failed checks.
- `batch` uses one model per eligible server, with up to 16 slots each. It skips other servers' models known to be unloaded.
- `team` appears when at least one other server has an eligible peer. Up to three peers write tests for the lead model's work. Select it explicitly with `--preset team`.

The CLI, MCP tools and ACP chat use that catalog without the home cluster's PS5 routing or automatic Splash fallback. The ACP menu lists `auto` and the generated presets. If the gateway reports no models, start a chat model and retry after discovery. If you see the bundled presets instead, check the URL and key and unset `GVS5H_PRESETS_FILE`, which forces a local file.

## Loop judge

The solver checks for exact repetition itself, so the gateway skips those requests. The optional [loop judge](gvs5h_local/loop_judge.py) also detects a model that keeps rephrasing the same thoughts. It sends the last 6,000 characters of thinking to the gateway's `/v1/decision` endpoint while the reply streams. Two positive results at least 3,000 characters apart stop the attempt. An error or a reply that takes three seconds or longer counts as a no.

By default the solver enables judging only when the presets document has `"loop_judge": true` at the top level. When the gateway loads a [small loop model](../gvs5h-router/README.md#optional-decision-models), it can enable judging automatically and send `"loop_judge_every": 6000` to set the interval in characters. Set `GVS5H_LOOP_JUDGE=1` to enable it or `GVS5H_LOOP_JUDGE=0` to disable it for the solver. These overrides leave exact repetition checks in place.

The solver skips judging for direct Splash requests and when there's no retry left. After a judge stops an attempt, the solver can retry once without judging the retry. If a streaming caller has already received output, the solver reports the loop to the caller.

## CLI usage

```bash
gvs5h-solve --preset auto --workdir /path/to/repo \
  --task "Implement foo" \
  --output-file src/foo.py \
  --context-file src/bar.py:1-120 \
  --verify-cmd "pytest tests/test_foo.py"
gvs5h-batch tasks.jsonl --preset auto --workdir /path/to/repo --checkpoint progress.jsonl
```

`gvs5h-batch` accepts a JSON array or one task object per line. It prints the results only when the whole batch finishes. Use `--checkpoint` to record completed tasks as they finish and resume an interrupted run.

## Home cluster

The machines and presets below apply to this repo's home cluster. The gateway combines its [base catalog](../control-plane/cluster_catalog.json) with live server information and serves it at `GET /v1/gvs5h/catalog`.

- **RTX 4090 (CachyOS Linux, Basalt v0.11.0-ada.3, CUDA 13.5, +700 MHz VRAM OC, `O_DIRECT`/`io_uring`, `idle-sleep`, `model-cache-mib: 28672`):** `qwen4-35b-a3b` (`home`, `CodeAgent-v3-IQ4NL-MTP`, `ple-io: ram`, 1M elastic KV, 22x `max-running`, `vram-reserve-mib: 512`, 4 GiB RAM + 50 GiB disk cache, vision+video, **307.8 t/s** live solo), `qwen4-35b-a3b-batch` (`home-batch`, 32x `1M` `int8` `spec=0`, `ple-io: ram`, **806-870 t/s** decode / **311.4 E2E**, **765 t/s** <4K), `muse-glimmer-1.5` (30B NVFP4, 8x 512K / auto-1M via `-1m`, DFlash-2 `spec: 16`, 4 GiB RAM + 50 GiB disk cache, vision+video, **104.6/383.6 t/s** 1-slot, **219 t/s** 8-slot), `muse-glimmer-1.5-swarm` (22x 64K `fp8` `spec=0`, **291.9 t/s** agg), `mistral5-nano` (95B Unbound MXFP4, 512K fast default / auto-1M >420K with 360K hysteresis, `expert-profile` + `ram-reserve-mib: 1024`, **220 t/s** conv / **1,064 t/s** struct on `ada.3`), `mistral5-nano-vision` (256K, Pixtral, >220K vision overflows to Glimmer), and experimental explicit-only `deepseek-v4.1-flash` (`1M` Abliterated EXL3 2.28bpw, DSpark `spec: 6`, `route-prior: 0.1`, `route-tail-skip: 3`, `prompt-replay: true`, **58.1 t/s** weighted / **84.3 t/s** struct / **33.4-35.2 t/s** warm long-ctx, 0 loops, gated `auto_selectable: false`, `supports_tools: false`, `overnight_only: true`).
- **Apple M5 Pro (Splash `1.8.1`, 15 GiB cap, `nvfp4`, `m5_max_lanes: 1`):** `qwen4-m5-pro` / `qwen4-m5-pro-1m` (1 lane x 1M ctx, **93.8-116.7 t/s**, text-only).
- **RTX 3080 (64 GB RAM, Strata `v0.2.37` on Gen4 SN850X, 5-mode auto-swap with 45s dwell guard):** `qwen4-3080` (`1x 1M` default, `STRATA_ADAPT_FETCH=2`, **200-236 t/s**), `qwen4-3080-256k` (`1x 256K`, **244-286 t/s**), `qwen4-3080-swarm` (`4x 32K`, `STRATA_BATCH_DF2=1`), `qwen4-3080-micro` (`8x 16K`, **167+ t/s**), plus **`mistral5-3080`** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` + CPU Pixtral vision, `1x 1M` elastic, **50-62 t/s**, zero SSD spill).
- **PS5 (`PS5LM` via HomeRouter):** `jev-decision` (4K ctx, single-call `gvs5h-auto` classifier at 269.8 ms median vs 353.0 ms concurrent 2-call, `P>=0.80` frontier swap gate, live ACP progress watchdog, board coach, test-board triage).

### Home presets

The gateway serves its shared `presets.json` at `GET /v1/gvs5h/presets`. By default the solver caches it in memory for 60 seconds and saves a copy on disk. If a fetch fails, it tries the cache and then its local presets. The gateway address, key file and default preset stay local.

Replies have no length or total time limit: the solver sends no `max_tokens`, so an engine can use the rest of its context, and it gives up only after 30 minutes without new output. `thinking_budgets` in `presets.json` limits thinking alone, per role and effort, so that a long think still ends in an answer.

#### Primary modes

- **`auto` (default on Mac):** PS5 `jev-decision` classifies each request and picks the best preset automatically:
  - Simple verified code: `home-race` (2x 4090 `home` + M5 + 1x 3080 1M race, falls back to `gvs5h-qwen4-256k-board`)
  - Multi-step 35B verified: `apex-multi` (4090 `home` 1M fast GVS5H)
  - Zero-swap 35B fallback board (>180K chars): `gvs5h-qwen4-256k-board` (4090 35B 1M slot 1 GVS5H + >=256K 3-peer test board: 4090 slot 2 + M5 1M + 3080 256K)
  - Warm 32K swarm single task: `swarm-board-32k` (2x 4090 32K + 1x 3080 32K)
  - Mid-tier 30B dense (Muse Glimmer 1.5 Heretic NVFP4, 8x 512K / auto-1M, vision+video, 3.1x fewer output tokens than Qwen4): `glimmer-solo` (verified single-task, auto-escalates to `gvs5h-glimmer-board`), `gvs5h-glimmer-board` (4090 Glimmer lead + cross-family 3-peer board: 4090 slot 2 + M5 1M + 3080 256K), `cascade-glimmer-8` (8x 512K wave-2 hard-queue batch, 219 t/s agg), `cascade-glimmer-22` (22x 64K fp8 swarm, 291.9 t/s agg)
  - Strongest overall & 1M long-context (frontier 95B Mistral 5 Nano, 512K fast / auto-1M ctx): `nano-solo` (verified tasks up to 1M ctx, 76/76 Suite 4, auto-escalates to `gvs5h-nano-swarm32k` <=120K or `gvs5h-nano-board` >120K on verify fail), `gvs5h-nano-board` (strongest long-context configuration: 4090 Mistral 5 Nano 95B GVS5H + M5 1M + 3080 256K test board), or `gvs5h-nano-swarm32k` (<=120K chars: 4090 Mistral 5 Nano GVS5H + PS5 5-peer 32K test swarm, verified 80/80 Suite 6)
  - Explicit sequential white-box audit: `gvs5h-nano-audit` (1-slot 4090 Mistral 5 Nano 1M Coder + 4x 3080 32K fuzzing swarm + cross-family M5 Pro `qwen4-m5-pro` White-Box Adversarial Auditor before Round 2, zero 3080 swap)
  - Bulk batches (`auto_batch`, with slow-slot handoff, dynamic wave-tail cutoff, and wave-boundary cross-family escalation):
    - `cascade-batch-32`: 41 arms (32x 4090 `home-batch` `spec=0` + 1x M5 + 8x 3080 16K), `minimal`, no gate (verified bulk waves, tools off)
    - `cascade-fast-22`: 31 arms (22x 4090 `home` + 1x M5 + 8x 3080 16K), `minimal`, no gate (verified, tools off, <=20K chars)
    - `cascade-32`: 31 arms, PS5 gate, `medium` (unverified, tools off, <=20K chars)
    - `cascade-28-32k`: 27 arms (22x 4090 32K + 1x M5 + 4x 3080 32K), PS5 gate (<=56K chars or tools on)
    - `cascade-8`: 7 arms (6x 4090 256K + 1x M5), PS5 gate (>56K chars)
- **`daily` (default on Steam Deck, Hermes-safe, zero heavy swap):**
  - Simple verified: `daily-race`
  - Multi-step / hard reasoning: `gvs5h-daily` (<=180K chars) or `gvs5h-daily-256k` (>180K chars)
  - Explicit peer board: `daily-board`
  - Bulk batch: `daily-batch` (concrete 4-slot pool: 1x 4090 `home` + 1x M5 + 3080 1M)
- **`gvs5h-overnight` (explicit opt-in experimental overnight mode, never auto-selected):**
  - Lead: `deepseek-v4.1-flash` (`1M` ctx, Abliterated `EXL3 2.28bpw`, `spec=6 + route-prior=0.1 + route-tail-skip=3 + prompt-replay`, gated `supports_tools: false`) paired with non-4090 helpers (`qwen4-m5-pro`, `qwen4-3080-256k`) and cross-family white-box auditor (`mistral5-3080`). For proven autonomous tool-calling accuracy, use `nano-solo` / `gvs5h-nano-swarm32k` / `gvs5h-nano-audit`.
- **`gvs5h-relay` (explicit opt-in, experimental, never auto-selected):**
  - DeepSeek only plans and reviews. `muse-glimmer-1.5` writes two drafts on the same 4090 while `qwen4-m5-pro` writes one and `mistral5-3080` writes tests. DeepSeek reviews the best draft, Glimmer repairs it, and `mistral5-3080` audits the repair. `mistral5-nano` on the 4090 finishes when the repairs still fail.
  - `swap_lead_node` lets one run swap models on the lead's machine, and the run leases every model it swaps to. `repair_model`, `finalize_model` and `audit_rounds` pick who repairs, who finishes, and which rounds may be audited.
- **4090 Gaming / Offline Auto-Offload & Standalone Zero-4090 Pools:**
  - `gvs5h-offload` (M5 1M GVS5H + size-tiered 3080 test board: 4x 32K / 1x 1M / 1x 256K)
  - `gvs5h-offload-nano` (64 GB 3080 `mistral5-3080` 95B Compact 1M GVS5H + M5 1M adversarial test peer), `nano-3080-solo` (3080 standalone 95B Compact 1M)
  - `offload-batch-16k` (9 arms: M5 + 8x 3080 16K), `offload-batch-32k` (5 arms: M5 + 4x 3080 32K)
  - `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (1x 1M), `micro-board-16k` (2x 16K board)
  - `mbp-1m` (1x M5 Pro 1M standalone / away-from-home offline direct Splash)

### Direct local Splash

With a local Splash key configured, the home solver can fall back to Splash at `http://127.0.0.1:8095/v1` when the gateway is unavailable. Profile changes use port 8096. Setting `GVS5H_DIRECT_SPLASH=1` or `GVS5H_OFFLINE=1` disables remote preset loading and requests direct Splash.

## T3 Code Native ACP Provider (`gvs5h-acp`)

`gvs5h-acp` (`python -m gvs5h_local.acp_bridge`) connects T3 Code to the solver as an `acpRegistry` provider.

```bash
gvs5h-acp --check
```

### Home cluster chat and caching

- **PS5 `jev-decision` progress watchdog & worker stall guard (no hardcoded round cap):** `GVS5H_ACP_MAX_ROUNDS` defaults to `0` (unlimited rounds while making real progress). Both `_handle_prompt` and `worker_agent.run_tool_worker` track exact `(call, output)` no-op duplicate pairs (never false-triggering when different commands return identical output or when checks re-run with new output) and reset their seen-pair state after workspace mutations or any passing solve. They also track parameter-normalized `tool_template_signature()` streaks (`template_streak`) so consecutive near-identical `run_command`/`read_file`/`run_python` sweeps differing only by numeric or hex literals emit an inline `[harness:batch]` hint at streak 6 (and every 4 rounds after) urging the model to batch the sweep into one loop instead of stepping one LLM round at a time. `_handle_prompt` also tracks non-solve inspection rounds (`inspect_since_solve`), repeated unfulfilled solver-dispatch announcements (`deferred_solves`), and `inspected_files` (carried across compactions so the orchestrator passes `context_files` to `gvs5h_solve` instead of re-reading files in circles). It calls `evaluate_turn_progress_ps5()` (`~0.2s`, strict enum `continue` / `nudge_synthesize` / `force_wrap`, deterministic offline fallback) on genuine stagnation (`dup>=3` or `stall>=2`, `tmpl>=10`, `exp>=4`, `inspect_since_solve>=8` on coding turns, `deferred_solves>=2`, `failed_solves>=2`, `fail>=4`) or periodically from round 14 onward (every 8 rounds), always nudging at least once before `force_wrap`. A 1-shot mid-turn narration guard also auto-continues if the model emits a short "I'll now..." status line without a tool call.
- **Basalt KV prefix cache, PS5 direct-to-solver kickoff, 3080 orchestration & live 750K Mistral solver:**
  - PS5 `jev-decision` (`gemma-4-E4B`) emits a `direct_solve` flag during turn triage (`GVS5H_DIRECT_SOLVE_KICKOFF=1`). On actionable coding/debugging/RE turns targeting a live Mistral preset, `_handle_prompt` skips the outer orchestrator chat turn and dispatches straight to the persistent live `750K` 4090 Mistral solver, keeping all RTX 3080 arms and M5 Pro free for actual work. Pure Q&A, research, `swarm_explore`, and batch prompts stay on the outer orchestrator.
  - When an outer orchestrator turn is needed on heavy `mistral5-nano` (`apex`) sessions, it runs on an RTX 3080 Qwen4 arm (`qwen4-3080-256k` for `gvs5h-nano-board`, `qwen4-3080-swarm` for `gvs5h-nano-swarm32k`/`gvs5h-nano-audit`, `qwen4-3080` for `nano-solo`, falling back to `qwen4-m5-pro` if the 3080 is offline) so the single-slot RTX 4090 stays dedicated to `mistral5-nano` with zero orchestrator KV eviction.
  - Across `gvs5h_solve` turns in the same ACP session, the `mistral5-nano` coding worker runs as a persistent live conversation (`<sid>.solver.json`) with a byte-identical system prompt and pinned session ID so Basalt's 4090 KV prefix stays warm across turns and only resets once context reaches `750K` tokens (`GVS5H_LIVE_SOLVER_MAX_TOKENS`, default `750000`).
  - Context-scaled compaction triggers at `750K` tokens (`GVS5H_1M_COMPACT_TOKENS`) for `>=512K` models (`deepseek-v4.1-flash`, `mistral5-nano`, `qwen4-35b-a3b`, `qwen4-m5-pro`) with `tail_keep=24`, `180K` for `>=256K` (`tail_keep=16`), and up to `46K` for smaller models, shrinking the kept tail below `55%` of trigger with a 6-message middle guard. Every real human user directive/correction is pinned verbatim across repeated compactions (and explicit session constraints are forwarded into `gvs5h_solve` worker prompts) so mid-thread "do not" constraints are never summarized away or overridden by docs on disk.
  - System prompts stay static across turns for a given `(cwd, preset, model)` by attaching volatile per-turn routing notes onto the user turn and stripping repeated identical `<t3_code_instructions>` blocks from the later turn rather than mutating turn 1.
  - `x-llm-flow-id` stays constant across all rounds of a session or worker arm (and includes `session_suffix` for parallel solver arms so Basalt spreads arms across slots), while per-round labels go in `x-client-request-id`.
- Worker subprocesses set `GVS5H_IN_WORKER_SANDBOX=1` to prevent accidental nested solver runs. This flag doesn't restrict filesystem access.
- **Compact LLM tool wire format & artifact access:** tool results sent to models across ACP, `swarm_explore`, and `worker_agent` use a 1-line `k=v` header plus raw unescaped newline-delimited body (with minified JSON fallback), eliminating JSON newline/quote escaping overhead and cutting `cluster_status` in `auto`/`daily` mode by ~98% (`6.2 KB -> ~120 B`) while preserving full structured `rawOutput` for T3 Code UI. Failed `gvs5h_solve` / `gvs5h_batch` headers retain `art=<artifact_dir>`, and `read_file` permits explicit reads inside `DEFAULT_ARTIFACT_ROOT` so the orchestrator can inspect `best_candidate/` and `notes.md` directly.
- **Splash single-lane gating in `swarm_explore`:** scouts draw from a dynamic slot queue gated by an `m5_max_lanes` semaphore so M5 Pro (`1` lane) is never oversubscribed alongside 2x RTX 3080 slots.
