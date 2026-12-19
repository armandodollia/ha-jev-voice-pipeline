# Programmatic Tool-Calling Benchmarks

[README](../README.md) · [All benchmarks](BENCHMARKS.md) · [gvs5h-local](../gvs5h-local/README.md)

Live runs comparing three `gvs5h-local` worker execution modes on Qwen4 35B-A3B. `run_python` wins on multi-step workspace tasks and high-fanout work across all three short-think Qwen4 nodes (RTX 4090, RTX 3080, and Apple M5 Pro after upgrading M5 Pro from stock Qwen4 to `ShortThink-CodeAgent-GSQ-RCO-GGUF`). No tools wins on self-contained prompts.

## Overview and architecture

| Machine | Engine | Model (at benchmark time) |
|---|---|---|
| RTX 4090 | Basalt | `ThinkingCap-Qwen4-35B-A3B` IQ4_XS + MTP |
| RTX 3080 | Strata | `ThinkingCap-Qwen4-35B-A3B` IQ3_XXS + DFlash2 |
| Apple M5 Pro | Splash `1.8.1` | Initially stock Qwen4 35B-A3B (Suite A/C baseline), upgraded to `ShortThink-CodeAgent-GSQ-RCO-GGUF` (follow-up below) |

These historical runs were recorded before the cluster standardized on `CodeAgent-v3` across all three Qwen4 nodes. The resulting `auto` routing rules below remain active in production.

| Mode | Setting | What the worker gets |
|---|---|---|
| `none` | `GVS5H_WORKER_TOOLS=0` | Single-shot JSON or text output, no tool loop |
| `standard` | `GVS5H_WORKER_TOOLS=standard` | 6 JSON tools: `list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command` |
| `python` | `GVS5H_WORKER_TOOLS=python` | One `run_python` tool in an isolated copy-on-write sandbox |

`run_python` scripts get a pre-imported `ws` helper: `ws.files`, `ws.grep`, `ws.read`, `ws.read_bytes`, `ws.write`, `ws.edit`, and `ws.sh`. `swarm_explore` scouts use a version of the same tool with `ws.write` and `ws.edit` disabled. Raw `open()` writes and shell redirects are not blocked, so the sandbox is not a security boundary.

The default, `GVS5H_WORKER_TOOLS=auto`, asks the PS5 `jev-decision` node (Gemma 4 E4B) to pick a `tool_mode` (`none`, `python`, or `standard`) per task or batch.

In the tables below, "ptok" means prompt tokens and "comp tok" means completion tokens. "Peak" is the largest single prompt in a run and "sum" is the total across rounds.

## Suite A: multi-step workspace tasks

32K slots, 30/30 pass.

- T1: audit of an 18-file codebase
- T2: parse a 64 KB binary (XOR + CRC)
- T3: 3-file bugfix with unit tests
- T4: triage 132 KB of logs across 6 files
- T5: build and test a C99 CLI

| Machine | Mode | Pass | Rounds | Tool calls | Max peak ptok | Sum ptok | Comp tok | Time |
|---|---|---|---|---|---|---|---|---|
| RTX 4090 | `standard` | 5/5 | 26 | 29 | 5,234 | 64,490 | 4,218 | 33.3 s |
| RTX 4090 | `python` | 5/5 | 19 (-27%) | 14 (-52%) | 4,613 | 35,139 (-45.5%) | 4,264 (+1%) | 26.0 s (-22%) |
| RTX 3080 | `standard` | 5/5 | 28 | 33 | 7,104 | 77,495 | 5,460 | 56.8 s |
| RTX 3080 | `python` | 5/5 | 24 (-14%) | 19 (-42%) | 5,207 (-27%) | 53,407 (-31.1%) | 5,285 (-3%) | 52.5 s (-7.6%) |
| M5 Pro | `standard` | 5/5 | 25 | 31 | 5,786 | 63,983 | 4,671 | 210.3 s |
| M5 Pro | `python` | 5/5 | 28 (+12%) | 23 (-26%) | 6,009 | 67,808 (+6%) | 7,075 (+51%) | 527.2 s (+151%) |

The initial M5 Pro slowdown came from stock Qwen4 (no short-think tuning, plus Splash's `medium` -> `high` reasoning-effort upcast) overthinking multi-file `ws.edit()` scripts.

### Follow-up: M5 Pro upgraded to `ShortThink-CodeAgent-GSQ-RCO-GGUF` + Splash effort fix

After switching M5 Pro Splash `1.8.1` (`13G` cap) to `Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF` and fixing Splash's `medium` -> `low` effort mapping and `thinking_token_budget` forwarding, a direct code-edit head-to-head (`calc.py` bugfix, both fixing the bug on round 2) flipped M5 Pro into a clean win for `run_python`:

| M5 Pro (`ShortThink-CodeAgent`) | Rounds | Sum ptok | Comp tok |
|---|---|---|---|
| `standard` (6 tools) | 2 | 8,067 | 518 |
| `python` (`run_python` + `ws`) | 2 | **5,654 (-30.0%)** | **426 (-17.8%)** |

That eliminated the old M5 Pro `single_code` downgrade in `gvs5h_local/router.py`, so `auto` now routes `python` uniformly across all three Qwen4 nodes.

## Suite B: three-way comparison with no tools

**T6: compact self-contained ARM32 cluster to JSON.** All modes passed 2/2. `none` used 8x to 12.5x fewer prompt tokens than the tool modes.

| Mode | Rounds | RTX 4090 ptok / time | RTX 3080 ptok / time |
|---|---|---|---|
| `none` | 1 | 673 / 2.1 s | 673 / 3.8 s |
| `standard` | 4 | 8,310 / 3.3 s | 8,437 / 5.7 s |
| `python` | 3 to 4 | 7,543 / 4.0 s | 5,413 / 5.7 s |

**T1 with an unpacked 18-file workspace.** `none` failed 0/2 because it cannot read workspace files. `python` passed 2/2 with 58% fewer prompt tokens than `standard` on the 4090.

**T3, 3-file bugfix.** With the files packed into the prompt, `none` passed 2/2 (1,540 ptok, 10.3 s and 12.6 s). On the unpacked workspace, `python` beat `standard`:

| Machine | `standard` ptok / time | `python` ptok / time |
|---|---|---|
| RTX 4090 | 24.0K / 12.9 s | 14.3K / 9.1 s |
| RTX 3080 | 27.5K / 22.0 s | 15.4K / 15.9 s |

## Suite C: parallel fan-out and multi-hop branching

Each tool call has 100 ms of simulated I/O. `standard` ran with parallel JSON tool calls enabled.

### S1: 2-service lookup, 1 hop

`standard` used fewer completion tokens (186 to 197, against 283 to 448). On a warm M5 Pro, `python` still finished faster:

| Mode (M5 Pro, warm) | Rounds | ptok | Time |
|---|---|---|---|
| `standard` | 2 | 2,978 | 19.9 s |
| `python` | 1 | 457 | 8.8 s |

### S2: 22-service fan-out with hashing

22 status checks, a deterministic filter, 14 config and metric fetches, then 4 incident fetches. That is 41 calls over 4 hops, about 65 KB of raw JSON, and a SHA-256 of the result.

| Mode | Pass | Rounds | Calls | Peak ptok | Sum ptok |
|---|---|---|---|---|---|
| `standard` | 0/3 | 5 | 43 | 22,243 to 22,254 | 61,838 to 61,849 |
| `python` | 3/3 | 1 | 1 | 616 | 616 |

`standard` filtered the 7 degraded services and computed mean CPU correctly, then failed the SHA-256 because it has no hash tool. Its peak prompt also overflows the 16K slots on the 3080 micro profile. `python` used 100x fewer prompt tokens (441 to 538 comp tok) and fits a 16K slot with 96% headroom.

| Machine | `standard` time | `python` time | Speedup |
|---|---|---|---|
| RTX 4090 | 164.7 s | 3.4 s | 48x |
| RTX 3080 | 181.5 s | 4.1 s | 44x |
| M5 Pro | 208.6 s | 29.0 s | 7.2x |

### S3: 22-service blast radius, no hashing

Dependency fetch, deterministic breadth-first search, then owner fetches, about 35 calls. Both modes passed 3/3.

| Machine | Sum ptok | Comp tok | Time |
|---|---|---|---|
| RTX 4090 | 27,149 -> 2,123 (-92.2%, 12.8x less) | 1,766 -> 476 (-73%) | 12.2 s -> 5.7 s (2.1x faster) |
| RTX 3080 | 27,133 -> 2,123 (-92.2%, 12.8x less) | 1,744 -> 514 (-70.5%) | 17.5 s -> 5.7 s (3.1x faster) |
| M5 Pro | 27,285 -> 4,642 (-83%, 5.9x less) | 1,873 -> 1,394 (-25.6%) | 102.6 s -> 69.0 s (1.5x faster) |

Each cell reads `standard -> python`.

## PS5 `tool_mode` routing accuracy

| Suite | Correct | Breakdown |
|---|---|---|
| Initial three-way suite | 15/15 (100%) | 5/5 `none`, 7/7 `python`, 3/3 `standard` |
| Expanded suite with S1 to S3 | 17/18 (94.4%), warm median 175.3 ms | The one miss picked `python` for S1, which beat `standard` on a warm M5 Pro anyway |

## Resulting `auto` rules

| `tool_mode` or case | What `GVS5H_WORKER_TOOLS=auto` does |
|---|---|
| `none` | Single-shot, and unlocks 31-arm `cascade-fast-22` / `cascade-32` on compact batches |
| `python` on all 3 Qwen4 nodes (4090, 3080, M5 Pro Splash) and 125B | Copy-on-write `run_python` + `ws` helpers (plus read-only `run_python` for `swarm_explore` scouts) |
| Tiny 1 or 2 lookup tasks and trivial edits | The 6 `standard` JSON tools |

Setting `GVS5H_WORKER_TOOLS` to `0`, `standard`, or `python` overrides `auto`.
