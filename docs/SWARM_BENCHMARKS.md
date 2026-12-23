# Local 4-Machine Swarm Benchmarks

[README](../README.md) · [All hardware benchmarks](BENCHMARKS.md) · [Programmatic tool benchmarks](benchmarks-programmatic-tools.md) · [Runnable SwarmBoard suites](../eval/swarm_board/README.md)

![December 2026 Cluster Benchmarks (CachyOS 4090 + 64GB 3080 + M5 Pro + PS5)](assets/gvs5h-dec2026-cluster-benchmarks.png)

![GVS5H 4-Machine Local Cluster Complete Benchmark Report](assets/gvs5h-complete-cluster-benchmarks.png)

I put together every swarm and multi-GPU benchmark we ran across the home cluster (RTX 4090 on Basalt 0.7.3 and `basalt-0100-ada1`, Apple M5 Pro on Splash 1.8.1, RTX 3080 on Strata 0.1.75.2, and a PlayStation 5 running PS5LM Gemma 4 E4B as the router). The short version: pairing Mistral 5 Nano 95B-A7B OpenUncensored MXFP4 (`mistral5-nano`) with our 5-peer 32K test swarm (`gvs5h-nano-swarm32k`) hit **80/80 (100.0%)** on Suite 6 Frontier Extreme in 168.3 minutes, tying blind Claude Opus 5.5 `high` and Sonnet 5.5 `high` locally. On Suite 4 Hardcore RFC, single-shot `nano-solo` also hit **76/76 (100.0%)** in 55.3 minutes (mixed Basalt 0.9.0/0.10.0), matching `gvs5h-swift-swarm32k` (76/76 in 37.2m) and Opus 5.5 `high` (76/76) while beating `swift-solo` (73/76). On Suite 5 Overnight Ultra-Hard, both `swift-solo` and `gvs5h-swift-swarm32k` hit 60/60 (100%). For bulk batch work, tuning each GPU individually put the cluster at 31 concurrent local arms with 820 tok/s decode on the 4090 alone and a 99.8% pass rate across 5,006 real firmware clusters.

## Hardware lineup (December 2026)

| Machine | GPU / Memory | Engine | Production Role |
|---|---|---|---|
| Desktop (CachyOS) | RTX 4090 (24 GiB, +700 MHz VRAM OC) + 64 GiB DDR5 | `basalt_ada` `0.10.0` (`io_uring` + `O_DIRECT`, `idle-sleep`) | 22-slot `home` (**249 t/s** solo) + 32-slot `home-batch` (`spec=0`, **806-870 t/s** decode, **311.4 E2E**), **Muse Glimmer 1.5 30B** (`8x 512K` @ 219 t/s / `22x 64K` @ 291.9 t/s), **Mistral 5 Nano 95B Unbound MXFP4** (`512K` @ **158 t/s** sustained / auto-1M), explicit/overnight **DeepSeek V4.1 Flash EXL3 2.28bpw** (`1M`, `spec=8 + route-tail-skip=2` @ **42-47 t/s**) |
| MacBook Pro | Apple M5 Pro (24 GiB unified) | Splash `1.8.1` (`15G` cap, `nvfp4`, text-only) | 1 lane up to 1M ctx (`CodeAgent-v3` IQ3_XXS, **93.8-116.7 t/s**), offline standalone fallback |
| Worker PC | RTX 3080 (10 GiB) + **64 GiB DDR4** | Strata `v0.2.37` (`0.1.89` + `ncx 0.1.88`) | 6-profile auto-swap: `qwen4-3080` (`1x 1M` default @ **200-236 t/s**, `1x 256K` @ **244-286 t/s**, `2x 64K` @ **193.5-251 t/s**, `4x 32K`, `8x 16K` @ **167+ t/s**) + **`mistral5-3080`** Compact 1M + CPU vision (**50.2-61.8 t/s**, 0 SSD spill) |
| PlayStation 5 | RDNA 2 iGPU (16 GiB unified) | PS5LM (`decision_seqs=64`) | Dedicated `/v1/decision` router (Gemma 4 E4B QAT, **269.8 ms** median single-call 3-field `gvs5h-auto` classifier vs 353.0 ms concurrent 2-call: 60/60 trivial, 60/60 UI/visual, 59/60 hard coding at `P>=0.80`, 0 FN) |

A Steam Deck runs the always-on control plane (`gateway.py`, `router.py`, and shared `/v1/gvs5h/presets`) so routing stays up even when a Windows PC is gaming.

## 1. SwarmBoard accuracy (Suites 1 to 6)

We ran six coding suites totaling over 120 end-to-end runs to figure out when a shared message board helps, when a bigger or newer model is required, and where local 35B, 95B, and 125B models stand against frontier cloud baselines.

### Hardcore 12-way RFC shootout (Suite 4, 76 hidden assertions)

Workers only saw a 2-case happy-path smoke script per task, then an immutable hidden suite graded four dense spec implementations: JSONPath RFC 9535 (20 tests), iCal RRULE RFC 5545 (18 tests), SQL three-valued logic (20 tests), and unified patch application (18 tests). Presets marked `(retired)` below were historical eval configurations removed when the roster was consolidated in `gvs5h-local/presets.json`.

| Preset | Setup | Pass | Wall Time | Comp. Tokens |
|---|---|---:|---:|---:|
| **`claude-opus-5.5-high`** *(cloud ref)* | Claude Opus 5.5 `high` blind baseline (Claude sub) | **76/76 (100.0%)** | **11.1m** | cloud |
| **`gvs5h-swift-swarm32k`** | Swift 1.5 125B (2-rd) + 5-peer 32K test swarm | **76/76 (100.0%)** | **37.2m** | **428.1K** |
| **`nano-solo` (OpenUncensored MXFP4)** | Mistral 5 Nano 95B-A7B OpenUncensored MXFP4 solo (mixed Basalt 0.9.0/0.10.0) | **76/76 (100.0%)** | **55.3m** | **328.3K** |
| **`nano-solo` (Unbound MXFP4)** | Mistral 5 Nano 95B-A7B Unbound MXFP4 solo (`max`, 157.4-159.3 t/s, 0 loops, 0 retries) | **75/76 (98.7%)** | **44.2m** | **418.7K** |
| `gvs5h-swift` *(retired)* | Swift 1.5 125B 4-round solo audit | 76/76 (100.0%) | 96.2m | 770.4K |
| **`gvs5h-nano-swarm32k`** | Mistral 5 Nano 95B-A7B MXFP4 (2-rd) + 5-peer 32K test swarm | **75/76 (98.7%)** | 110.1m | 651.3K |
| `gvs5h-swift-board` | Swift 1.5 125B (2-rd) + 3-peer 64K test board | 74/76 (97.4%) | 41.7m | 404.4K |
| `apex-board` *(retired)* | Swift 1.5 125B lead + 35B 64K peer board | 74/76 (97.4%) | 53.9m | 683.0K |
| `swift-solo` | Swift 1.5 125B solo (`xhigh`) | 73/76 (96.1%) | 21.3m | 192.4K |
| `apex-multi` | Qwen4 35B GVS5H plan + ledger (fast) | 60/76 (78.9%) | 9.6m | 140.6K |
| **`glimmer-solo` (Run #2, R3)** | Muse Glimmer 1.5 30B Heretic NVFP4 solo (`high`, 4090 `basalt_ada 0.10.0`) | **76/76 (100.0%, 4/4)** | **18.7m** | **133.9K** |
| **`glimmer-solo` (Run #1)** | Muse Glimmer 1.5 30B Heretic NVFP4 solo (`high`, 4090 `basalt_ada 0.10.0`) | **75/76 (98.7%, 3/4)** | **17.6m** | **121.0K** |
| `gvs5h-nano-swarm32k` *(post-R3 advisory)* | Mistral 5 Nano 95B (2-rd) + 5-peer 32K advisory test swarm (`unified_patch` stalled) | 57/76 (75.0%, 2/4) | 132.5m | 1,218.6K |
| `gvs5h-qwen4` *(retired)* | Qwen4 35B 4-round solo audit | 60/76 (78.9%) | 49.1m | 819.2K |
| `apex-swift` *(retired)* | 125B cascade with 35B fast race | 59/76 (77.6%) | 14.4m | 244.0K |
| `home-board` *(retired)* | Qwen4 35B 4-peer board | 52/76 (68.4%) | 27.1m | 676.5K |
| `home-race` | Qwen4 35B parallel race baseline | 45/76 (59.2%) | 13.4m | 311.5K |

Four things stood out. First, two 100% local setups matched blind Claude Opus 5.5 (`high`) at 76/76 (100%): `gvs5h-swift-swarm32k` in 37.2 minutes, and single-shot `nano-solo` (`mistral5-nano` 95B-A7B OpenUncensored MXFP4 on `basalt-0100-ada1`, run across mixed Basalt 0.9.0/0.10.0) in 55.3 minutes with zero peer board and zero cloud quota. Second, Mistral 5 Nano beat Swift 1.5 solo (76/76 vs 73/76) and also cleared Suite 6 at 80/80 vs 78/80, making it the recommended new apex tier. On Suite 4, `gvs5h-nano-swarm32k` finished at 75/76 (98.7% in 110.1m, 651.3K completion tokens), missing only `correlated_scalar_subquery_where` on `sql_3vl`, which shows single-shot `nano-solo` is already strong enough on RFC-sized tasks without spending a second round. Third, Qwen4 35B hit a hard accuracy ceiling at 78.9% (60/76) even when we gave it 49 minutes and 819K tokens of self-auditing. Fourth, putting a fast 35B race in front of Swift 1.5 (`apex-swift`) hurt accuracy because the 35B workers passed the tiny smoke test early and returned a 77.6% solution before 125B ever ran. Keeping a large lead as the sole coder and letting the 35B swarm write adversarial edge-case tests on the shared board (`gvs5h-swift-swarm32k`) got the same 76/76 as 4-round solo auditing in 37.2 minutes instead of 96.2 minutes.

### Overnight ultra-hard and 70K long-context (Suite 5, 60 clean assertions)

To push past single-file tasks, Suite 5 added a 15-file, 70K-token multi-tenant ledger repo with six cross-file bugs (`repo_bugfix_70k`), a Hindley-Milner Algorithm W typechecker (`hm_typecheck`), Raft Figure 8 consensus and snapshot installation (`raft_consensus`), and HTTP/2 HPACK (`http2_hpack`).

| Preset | `repo_70k` (20) | `hm_type` (20) | `raft` (20) | Clean Total | Clean Time | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|
| **`swift-solo`** | 20/20 | 20/20 | 20/20 | **60/60 (100%)** | **12.8m** | **257.1K** |
| **`gvs5h-swift-swarm32k`** | 20/20 | 20/20 | 20/20 | **60/60 (100%)** | 25.6m | 634.0K |
| `gvs5h-swift` *(retired)* | 20/20 | 19/20 | 20/20 | 59/60 (98.3%) | 73.5m | 857.7K |
| `gvs5h-qwen4-256k-board` | 20/20 | 14/20 | 20/20 | 54/60 (90.0%) | 17.7m | 730.0K |
| `swift-2x128k-board` (pre-fix) | 20/20 | 10/20 | 15/20 | 45/60 (75.0%) | 46.0m | 1,061.0K |

Two real bugs came out of this run. On `http2_hpack` (excluded from the clean/60 column), `swift-2x128k-board` downloaded PyPI's `hpack` package into `/tmp` to pull the 257-code RFC 7541 Huffman table while the single-coder runs burned through their tool rounds trying to recall all 257 bitstrings from memory. More importantly, `swift-2x128k-board` dropped `hm_typecheck` and `raft_consensus` because the faster 35B peers on the board passed the smoke script first and got picked as winners over the two 125B leads. We fixed that in `solver.py` with `lead_only_winners: true` and a lead-aware grace window, so 35B peers can still post findings and break edge cases without preempting a 125B lead.

The all-35B 256K board (`gvs5h-qwen4-256k-board`) was a nice surprise on long context: it cleared the 70K repo in 3.3 minutes (20/20) and Raft in 2.7 minutes (20/20), only losing ground on Hindley-Milner (14/20).

### Frontier Extreme shootout (Suite 6, 80 hidden assertions)

Because `gvs5h-swift-swarm32k` maxed out Suites 4 and 5 at 100%, we built Suite 6 (`frontier_extreme_bench.py`, reference-verified 80/80, Python 3.12 stdlib only) to test where local models break relative to blind cloud baselines: an SSA optimizing compiler + IR VM (`ssa_opt_compiler`), a Cahill Serializable Snapshot Isolation MVCC database with range/index `SIREAD` locks and CRC32 WAL (`ssi_mvcc_engine`), a 2WL/1-UIP CDCL SAT + incremental EUF congruence-closure SMT solver (`cdcl_euf_smt`), and a 19-file ~100K-token distributed ledger repo with 8 interacting cross-file bugs (`dist_ledger_100k`).

| Setup | `dist_ledger_100k` | `ssa_opt` | `ssi_mvcc` | `cdcl_euf_smt` | Total (80) | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| **`claude-opus-5.5-high`** *(cloud ref)* | **20/20** (1.0m) | **20/20** (3.9m) | **20/20** (3.7m) | **20/20** (3.2m) | **80/80 (100.0%)** | **11.8m** |
| **`claude-sonnet-5.5-high`** *(cloud ref)* | **20/20** (1.9m) | **20/20** (7.0m) | **20/20** (6.7m) | **20/20** (7.0m) | **80/80 (100.0%)** | **22.6m** |
| **`gvs5h-nano-swarm32k`** *(local 95B)* | **20/20** (38.1m) | **20/20** (35.0m) | **20/20** (37.6m) | **20/20** (57.6m) | **80/80 (100.0%)** | 168.3m |
| **`gvs5h-swift-swarm32k`** *(local 125B)* | **20/20** (11.8m) | **20/20** (38.5m) | **19/20** (39.2m) | **19/20** (50.3m) | **78/80 (97.5%)** | 139.8m |
| **`claude-haiku-5.5-high`** *(cloud ref)* | **20/20** (3.1m) | **20/20** (7.5m) | 13/20 (3.0m) | **20/20** (4.6m) | **73/80 (91.2%)** | 18.2m |

The first local pass on Suite 6 with Swift 1.5 scored 53/80 (66.2%) because four harness bottlenecks got in the model's way: workers lacked native `write_file`/`edit_file` in `python` mode (forcing 10-round triple-quoted string chunks), Round 2 sandboxes started without prior `best_files` on disk, failing peer tests pointed at blocked host paths outside the sandbox, and a fixed 24-round turn cap cut off `cdcl_euf_smt` mid-debug. Fixing all four in `gvs5h-local` (including unlimited advancing turns with 4-round stall detection and `_peer_audit/` sandbox staging) lifted `gvs5h-swift-swarm32k` to **78/80 (97.5%)**, beating Claude Haiku 5.5 `high` (73/80, which dropped 7 write-skew and anomaly checks in `ssi_mvcc_engine`).

Swapping the lead coder to Mistral 5 Nano 95B-A7B OpenUncensored MXFP4 (`mistral5-nano` on `basalt-0100-ada1`) with the same 5-peer 32K test swarm (`gvs5h-nano-swarm32k`) closed those last 2 assertions and hit **80/80 (100.0%)** in 168.3 minutes (844.5K completion tokens), tying blind Claude Opus 5.5 `high` and Sonnet 5.5 `high` with zero cloud quota. It passed both edge cases that had stopped Swift 1.5: Cahill's second committed-pivot rule for read-only `T3` in `ssi_mvcc_engine` and minimal `explain()` pruning in `cdcl_euf_smt`.

For comparison, our earlier 125B-audits-125B ablation (`gvs5h-swift-2x128k-audit`: 4090 `2x 128K` Lead Coder + 125B blind deep-invariants tester + post-Round-1 white-box 125B adversarial auditor + 4x 3080 32K fuzzers, zero M5 Pro) scored **19/20** (122.5m) on `ssi_mvcc_engine` and **17/20** (118.9m) on `cdcl_euf_smt` (**36/40** in 241.4m vs `gvs5h-swift-swarm32k`'s **38/40** in 89.5m). The 125B white-box auditor caught and fixed two real Round 1 bugs on `ssi_mvcc_engine`, but all three Swift 1.5 instances still missed the same read-only `T3` check, and the longer Round 2 churn regressed two congruence-closure checks on `cdcl_euf_smt`. Same-model self-review catches implementation mistakes rather than shared parametric blindspots, while changing model families to `mistral5-nano` cleared all 80 assertions.

### Earlier suites and effort tuning (Suites 1 to 3 + Basalt 0.7.3)

- **Suite 1 (5 visible-verify tasks):** When workers have the real test suite, `home-board` and `home-race` both passed 5/5, but `home-board` finished 26.8% faster (16.8m vs 22.9m) and used 61.2% fewer completion tokens (184.2K vs 474.9K) because workers shared failures instead of repeating them.
- **Suites 2 and 3 (hidden assertions):** `home-board` edged `home-race` at 82/87 vs 81/87 on the 6-task suite, and `home-board-v2` edged `apex-board` at 41/45 vs 40/45 on the 3-hard subset.
- **Basalt 0.7.3 CodeBench (18 tasks x 6 seeds = 108 runs):** CodeAgent-v3 on a cool NVMe SSD scored 87/108 at `xhigh` vs 80/108 at `high` (and 38/40 on tool calling). Moving the model packs off the throttling boot SSD next to the 4090 cut load times from 582s to 16 to 45s (and 540s to 101s for Swift 1.5) and stopped sustained decode from dropping off after 20 minutes.
- **2x 128K Swift 1.5 live check:** Using `max-running: 2` (`kv-resident: 32768`, zero-byte NTFS hardlink) on the 4090 held 94.5 tok/s aggregate across two concurrent 128K streams (23.3/24.0 GiB VRAM, 3.8 GiB free RAM, zero OOM).

## 2. Multi-GPU concurrency scaling

Running a live firmware-mapping wave across all three machines let us measure real batch throughput instead of synthetic single-prompt numbers. Every machine had its own sweet spot, and pushing past it made things slower.

### RTX 4090 Basalt 0.7.3 slot sweep

On ~7K-token prompts (`minimal` effort, all experts VRAM-resident at 13.8 GiB), we restarted Basalt mid-wave from 21 up to 30 slots.

| Slots | Summed Decode (tok/s) | E2E Batch Rate (tok/s) | Notes |
|---:|---:|---:|---|
| 21 | 808 | 627 | Current clocks |
| **22** | **820** | **643** | **Production setting (`max-running: 22`)** |
| 23 | 805 | 620 | Within 4% of 22 |
| 24 | 734 | 653 | Prior clocks |
| 26 | 697 | 604 | Prior clocks |
| 28 | 599 | 513 | Queues up to 5 deep |
| 30 | 509 | 439 | Severe decode drop |

Leaving extra headroom on the engine (`max-running: 28` with 22 batch arms) also backfired because retries and other traffic filled the spare slots and dropped decode 21% (to 641 tok/s). Matching the engine cap to the batch at 22 slots won on both decode and end-to-end throughput.

### RTX 3080 Strata `micro` scaling

On the 10 GiB RTX 3080 (`8x 16K` stock `micro`, 3.19 GiB expert cache in VRAM), aggregate speed climbed with concurrency up to 8 streams. Turning on per-slot DFlash2 drafting (`BATCH_DF2`) hurt at high concurrency because the eight drafters stole VRAM from the expert cache (dropping resident experts from 2,600 to 2,280 and leaving 249 MiB free).

| Concurrent Streams | Stock `micro` (tok/s total) | Per-Slot DFlash2 (tok/s total) |
|---:|---:|---:|
| 1 | 139 to 141 | 129 to 134 |
| 2 | 133 to 134 (68/stream) | 132 to 135 (72/stream) |
| 4 | 150 (39/stream) | 141 (38/stream) |
| **8** | **166 to 168 (22/stream)** | 132 to 152 (17 to 20/stream) |

### Apple M5 Pro Splash 1.8.1 scaling and KV format

The M5 Pro behaved the opposite way. Adding lanes did not add aggregate throughput because Splash's memory claim queued the second request for 14 to 34 seconds until the first finished, and wider profiles evicted routed experts from unified RAM.

- **`1m` (1 lane, `nvfp4`):** 116.7 tok/s peak. On live wave traffic, `nvfp4` ran 93.8 tok/s median (52% experts in RAM) vs 85.5 tok/s on `int8` KV (46% experts, 9% slower).
- **`512x2` (1 to 4 streams):** Flat at 103 to 109 tok/s total regardless of stream count.
- **Wider legacy profiles:** `4x 64K` dropped to 91.5 tok/s, `5x 32K` to 87.9, `6x 16K` to 74.2, `7x 16K` to 59.5, and `6x 32K` to 42.1.

Because of that, production locks `m5_max_lanes: 1` on `1m` (`nvfp4`) and uses Splash's own memory governor instead of one-shot macOS free-RAM checks. We also added two batch scheduler fixes in `solver.py`: a slow-node wave-tail cutoff (so the 3080 and M5 Pro stop grabbing tail items once the 4090 can clear the rest faster) and fast-node escalation (failed 3080/M5 attempts go straight to the 4090).

## 3. Programmatic tool calling (`run_python` vs 6-tool loop)

Giving local workers a single `run_python` tool inside a copy-on-write sandbox (with pre-imported `ws` helpers) beat the standard 6-tool JSON loop on every multi-step workload across all three nodes. Full breakdown is in [docs/benchmarks-programmatic-tools.md](benchmarks-programmatic-tools.md).

| Workload | RTX 4090 | RTX 3080 | Apple M5 Pro |
|---|---|---|---|
| Suite A: 5 workspace tasks (30/30 pass) | -45.5% ptok, -22% time | -31.1% ptok, -7.6% time | -30.0% ptok, -17.8% ctok (after ShortThink/CodeAgent upgrade) |
| Suite C S2: 22-service fan-out + SHA-256 | **48x faster** (3.4s vs 164.7s), 3/3 vs 0/3 | **44x faster** (4.1s vs 181.5s), 3/3 vs 0/3 | **7.2x faster** (29.0s vs 208.6s), **100x fewer ptok** |
| Suite C S3: 22-service blast radius (BFS) | 12.8x fewer ptok, 2.1x faster | 12.8x fewer ptok, 3.1x faster | 5.9x fewer ptok, 1.5x faster |

For self-contained prompts (like compact firmware clusters), `tool_mode=none` used 8x to 12.5x fewer prompt tokens than either tool mode (673 ptok, 2.1s on the 4090) and unlocked the 31-arm `cascade-fast-22` batch pool. The PS5 `tool_mode` router picked the right mode on 17 of 18 test prompts (94.4%) at 175.3 ms median.

## 4. Multi-tier cascades and real production waves

- **JobCraft SPA cascade:** A 4-tier Qwen4-Swarm cascade (Gemini 4 Neon + 4090 swarm + M5 Pro + 3080 + PS5) finished safe mode in 38.0s and YOLO+Test in 130.2s (46 screens, 10/10 flows, 9/10 local unstuck) while cutting cloud tokens 66% vs the flat baseline (238.2s, 36 screens, 0 local recovery).
- **Real multi-page web app mapping:** The same 4-tier cascade mapped 77 screens, 70 edges, and 10/10 insertion points in 578.3s using 3 cloud calls (18,541 tokens), an 89.5% cloud token drop from the earlier 17-call / 176,216-token run (895.1s).
- **Live firmware mapping waves (zero cloud tokens):** Wave 9b processed 5,006 clusters at 550K to 640K output tokens per 10 minutes with only 9 failures (99.8% pass, 0 output-token truncations). Waves 22 and 23 cleared 212/212 clusters (100% pass) across all three GPUs.
- **PS5LM decision router:** Tuned Gemma 4 E4B QAT passed 143/143 Home Assistant voice cases at 341 ms median with 0 fallback actions, 18/18 on the hard-coding classifier (~0.5s in parallel with routing), and 17/18 on `tool_mode`.

## 5. December 2026 CachyOS, 64 GB RTX 3080, and Council Auto-Router Benchmarks

- **CachyOS RTX 4090 `home-batch` 32x (`spec=0`, `int8`, `vram-reserve-mib: 512`):** On real 14.3K-token JSON firmware clusters, `spec=0` peaked at **806 med / 870 peak decode (311.4 E2E, +9% vs `spec=8`'s 286 E2E)** at 22 slots and reached **765 tok/s** at 32 slots on short <4K prompts (vs 472 on `spec=8`). Lowering `home`'s `vram-reserve-mib` from 1536 to 512 freed +1 GiB of KV headroom on CachyOS Wayland.
- **64 GB RTX 3080 Strata `v0.2.37` 6-profile tuning (`1x 1M` default + `mistral5-3080` Compact 1M):** Enabling Windows `High performance` + `STRATA_BATCH_DF2=1` jumped `qwen4-3080` (`1x 1M` default, `--kv k8v4 --kv-resident 20480`, `--ple-io direct`, `STRATA_ADAPT_FETCH=2`) to **200-236 tok/s** (12-20s load, 29-33.6 / 63.9 GiB RAM), `qwen4-3080-256k` (`1x 256K`) to **244 cold / 286 warm tok/s**, and legacy `64k` (`2x 64K`) to **193.5 cold / 239-251 warm tok/s** (166 tok/s agg at 2x). Upgrading `mistral5-3080` to **Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata** (35.53 GiB, `--ctx 1048576`, CPU Pixtral vision, `NCX_PROMO_BUDGET=4`, `cpu=auto`) reached **50.2 tok/s** on 4K real code prompts and **59.6-61.8 tok/s** on short-prompt decode (3,100 tok/s 4K prefill, 9.06 GiB VRAM, 40.8/63.9 GiB RAM, 35.4s switch) with zero SSD spill.
- **Mistral 5 Nano 95B Unbound MXFP4 (`nokeepai/Mistral-5-Nano-95B-A7B-Unbound-Basalt`, 55.15 GiB, live 4090 default):** Verified tool calling (`16.26s` cold load + call) and Pixtral vision (`19.66s`), and scored **75/76 (98.7%)** on uncapped Suite 4 solo (`effort=max`, `temperature=1.0`, `top_p=1.0`, `min_p=0.005`) in **44.2 min** (`2,650.09s`, `418,668` tok, **157.4-159.3 t/s** sustained, 0 loops, 0 retries, 4/4 first-attempt smoke passes — 11.1m faster than the 55.3m OpenUncensored baseline; `jsonpath` 20/20, `rrule` 18/18, `sql_3vl` 19/20, `unified_patch` 18/18).
- **Muse Glimmer 1.5 (`glimmer-solo`, 30B NVFP4, 8x 512K) on Suite 4 Hardcore (2 independent live runs, official `hardcore_4task_bench.py` grader):** Run #1 scored **75/76 (98.7%, 3/4)** in **17.6 min** (121.0K completion tokens, missing only 1 JSONPath assertion). Run #2 scored **76/76 (100.0%, 4/4)** in **18.7 min** (`1,124.8s`, median `275.9s`, p95 `366.0s`, 133.9K completion tokens: `20/20` jsonpath, `18/18` rrule, `20/20` sql_3vl, `18/18` unified_patch). Combined across both runs: **151/152 (99.3%, 7/8 fully solved)** in **18.2 min average** — 3.0x faster than `nano-solo` (76/76 in 55.3m) while running 8x 512K concurrent slots in 24 GB VRAM.
- **Post-R3 `gvs5h-nano-swarm32k` live Suite 4 gate (advisory peer tests, official grader):** Scored **57/76 (75.0%, 2/4 fully solved, 3/4 smoke passed)** in **132.5 min** (`7,951.8s`, median `2,002.9s`, p95 `2,894.5s`, `served_model_mismatch=False` on all 4 tasks; 4 concurrent 3080 `swarm` workers verified live at 44–70 t/s each). Advisory peer tests prevented all false rollbacks (`jsonpath` 20/20, `rrule` 18/18, `sql_3vl` 19/20 despite 13/15 failing blind 35B peer tests), while `unified_patch` stalled on turn 36 before writing the file. Because `nano-solo` (76/76 in 55.3m) and `glimmer-solo` (75/76 + 76/76 in 17.6–18.7m) beat the upfront board on both accuracy and speed, frontier Auto mode now defaults to `nano-solo` (and mid-tier to `glimmer-solo`), making upfront peer boards strictly explicit opt-in or automatic verify-fail fallback (`fallback_preset`), and `worker_agent.py`'s turn-20 nudge now tells `python`-mode workers to use `ws.write(...)` / `ws.edit(...)`.
- **Live cross-family white-box auditor (`mistral5-3080`):** Ran 8 tool calls in **67.7s** and proved a real signed-basis-point bug (`Money(100).mul_bps(-5000)` returned `+50` instead of `-50`) in `qwen4-m5-pro`'s candidate.
- **PS5 `jev-decision` paired 60-prompt `gvs5h-auto` classifier benchmark (3-field schema, `multi_file` removed):** **60/60 (100%)** `is_trivial`, **60/60 (100%)** `ui_visual`, **59/60 (98.33%, TP=20/20, FN=0, FP=1)** `hard_coding` & 3-way tier across all thresholds `0.70–0.90` (`min_TP_prob=0.9098`). Measured wall-clock latency: **269.8 ms** median (p95 **368.9 ms**) vs **353.0 ms** median (p95 **410.1 ms**) for the actual concurrent legacy 2-call pair (**1.31x** real speedup, 50% fewer PS5 calls).
- **250-prompt real-run shadow replay (1,000 routing decisions across 4 cluster states):** Unified catalog router matched 250/250 on `idle_home` (37 `mistral5-nano`, 213 `qwen4-35b-a3b`), reused warm 8-slot `muse-glimmer-1.5` for 213/213 standard tasks while escalating 37/37 frontier tasks to `mistral5-nano`, protected warm `deepseek-v4.1-flash` with **0/250** interactive turns ever routed to DeepSeek (37 frontier -> `mistral5-3080`, 213 standard -> `qwen4-3080`), and matched 4090-offline offload cleanly (37 `mistral5-3080`, 213 `qwen4-3080`).
- **DeepSeek V4.1 Flash (`EXL3 2.28bpw` abl + `spec=8`, `route-prior=0.1`, `route-tail-skip=2`) live diagnostic & Suite 4:** Upgrading from `UD-IQ1_M` to `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` with `spec=8 + route-tail-skip=2` doubled sustained decode speed to **42.2-47.0 tok/s**. On uncapped Suite 4 with streaming repetition-loop detection, it cleared `jsonpath_rfc9535` **20/20** (19.0m, 53.7K tok, 47.0 t/s), `rrule_rfc5545` **18/18** (25.6m, 64.8K tok, 42.2 t/s), and `unified_patch` **18/18** (attempt 1 caught a real `p=104` reasoning loop at 10.1m; attempt 2 recovered at `temp=0.75, presence_penalty=0.35` in 24.8m, 65.4K tok), while `sql_3vl` was aborted by a pre-R20 content-check false positive on legitimate SQL `LENGTH`/`UPPER` branches (confirming why `gvs5h_local/gateway.py` restricts paragraph-loop checking to `reasoning` only). Because wall-clock latency remains ~1.7-2x slower than `nano-solo` (44.2-55.3m) and ~4-5x slower than `glimmer-solo` (18.2m), DeepSeek remains strictly explicit/overnight (`auto_selectable: false`, `supports_tools: false`, `overnight_only: true`).

## What these numbers changed in production

Every default in `gvs5h-local` and `scripts/gateway.py` is now driven by the single declarative capability catalog (`cluster_catalog.json`) and unified routing core (`routing_core.py` / `gvs5h_routing.py`):

1. **Self-adapting `auto` mode (`gvs5h-auto`):** Single-call PS5 classification (`P>=0.80` frontier swap gate) + catalog-driven scoring with modality awareness (text/image/video/tools), >420K / <360K hysteresis promotion, >220K vision overflow to Glimmer, active-slot / lease protection, and automatic gaming offload (`mistral5-3080` for frontier, `qwen4-3080` / `qwen4-m5-pro` for standard).
2. **Hermes-safe `daily` mode (`gvs5h-daily`):** Zero heavy-model swaps, warm multi-slot reuse (`home` / `muse-glimmer-1.5`), and concrete `daily-batch` slot pools.
3. **Bulk batch waves up to 41 arms:** `cascade-batch-32` (`32x` 4090 `home-batch` `spec=0` + `1x` M5 Pro + `8x` 3080 `16K`), `cascade-fast-22` / `cascade-32` (31 arms), `cascade-28-32k` (27 arms), `cascade-glimmer-8` / `22` (wave-2 cross-family escalation), with dynamic wave-tail cutoff and systemic >60% identical-error circuit breaker.
4. **Proven solo-first frontier solvers (`nano-solo` + `glimmer-solo`, opt-in boards/audit):** Frontier Auto defaults to `nano-solo` (`Mistral-5-Nano-95B-A7B-Unbound-MXFP4`, 75/76 Suite 4 in 44.2m at 158 t/s; prior OpenUncensored 76/76 in 55.3m; automatic `fallback_preset` to `gvs5h-nano-swarm32k` only on verify failure), mid-tier defaults to `glimmer-solo` (75/76 + 76/76 Suite 4 in 17.6–18.7m), upfront peer boards (`gvs5h-nano-swarm32k`, historical 80/80 Suite 6) and cross-family white-box auditing (`gvs5h-nano-audit` on 3080 `qwen4-3080-256k` / `mistral5-3080`) are explicit opt-in, and `deepseek-v4.1-flash` (`EXL3 2.28bpw`, 42-47 t/s) stays strictly explicit/overnight (`auto_selectable: false`, `supports_tools: false`).
5. **Workers never stop mid-fix on a fixed turn count:** `worker_agent.py` defaults to `GVS5H_WORKER_TOOL_ROUNDS=0` (unlimited while files or observations change, stopping automatically after 4 stalled rounds) with single outer commit ownership so failed fallbacks never overwrite verified files.
