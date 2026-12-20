# GVS5H Swarm Board & Accuracy Benchmarks

[Unified 4-Machine Swarm Benchmarks](../../docs/SWARM_BENCHMARKS.md) · [Complete Cluster Chart](../../docs/assets/gvs5h-complete-cluster-benchmarks.png) · [Interactive Poster](../results/swarm_board/complete_cluster_benchmarks.html)

![GVS5H Complete Benchmark Campaign](../../docs/assets/gvs5h-swarm-board-benchmarks.png)

This folder contains the runnable benchmark suites used to evaluate GVS5H orchestration modes across the local 4-machine cluster (RTX 4090, Apple M5 Pro, RTX 3080, PS5 `jev-decision`). Active production presets tested here include `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swift-solo`, `gvs5h-swift-board`, `gvs5h-swift-swarm32k`, `swift-2x128k-board`, `nano-solo`, and `gvs5h-nano-swarm32k` (Mistral 5 Nano 95B-A7B OpenUncensored MXFP4 on `basalt-0100-ada1`). Presets marked `(retired)` in the historical tables below (`home-board`, `apex-swift`, `gvs5h-qwen4`, `apex-board`, `gvs5h-swift`) were superseded by those winners and removed from `gvs5h-local/presets.json`.

## Suites

1. **`ab_5task_bench.py` (Suite 1, 5 visible-verify tasks)**
   - Tasks: `expr_eval`, `cron_sched`, `mini_regex`, `mvcc_wal_kv`, `diff3_merge`
   - Purpose: Measures wall-clock time and completion token efficiency when workers have the full verifier.
   - Results: `../results/swarm_board/ab_5task_results.json` (`home-board` cut completion tokens 61.2% and wall time 26.8% vs `home-race`, both 5/5 pass).

2. **`accuracy_hidden_bench.py` (Suites 2 & 3, 6 tasks, 87 hidden edge-case assertions)**
   - Tasks: `semver_range`, `gitignore_match`, `rfc3986_uri`, `http_cache_rfc9111`, `sql_window_eval`, `cron_tz_dst`
   - Purpose: Workers only see a 2-case happy-path smoke script. An external hidden test suite grades the produced module after `solve_task` finishes.
   - Results: `../results/swarm_board/accuracy_hidden_results.json` and `../results/swarm_board/apex_vs_qwen4_3hard_results.json`.

3. **`hardcore_4task_bench.py` (Suite 4, 4 dense RFC/spec tasks, 76 hidden edge-case assertions)**
   - Tasks: `jsonpath_rfc9535` (20), `rrule_rfc5545` (18), `sql_3vl` (20), `unified_patch` (18)
   - Purpose: Stress-tests edge-case accuracy where 35B baselines drop into the 59% to 79% range. Smoke scripts run from an immutable sibling directory so workers cannot overwrite them.
   - Results: `../results/swarm_board/hardcore_4task_10way_results.json` (12 local presets + Opus 5.5 cloud ref, 52 runs).

4. **`overnight_ultrahard_bench.py` (Suite 5, 4 ultra-hard & long-context tasks, 80 hidden assertions)**
   - Tasks: `repo_bugfix_70k` (15-file ~70K-token multi-tenant ledger repo with 6 cross-file bugs and invariants spread across the start, middle, and tail of a 258 KB doc), `hm_typecheck` (Hindley-Milner Algorithm W with occurs check, records, and ADT exhaustiveness), `http2_hpack` (RFC 7541 Appendix B Huffman + Appendix C vectors + dynamic table updates), `raft_consensus` (Raft Figure 2, Figure 8 commitment safety, and Section 7 `InstallSnapshot`).
   - Results: `../results/swarm_board/overnight_ultrahard_results.json` (5 presets, 20 runs).

5. **`frontier_extreme_bench.py` (Suite 6, 4 frontier-breaking tasks, 80 hidden assertions, reference-verified 80/80)**
   - Tasks: `ssa_opt_compiler` (CFG, Cooper-Harvey-Kennedy dominators & dominance frontiers, minimal phi, SCCP + side-effect DCE + copy elim, parallel-phi IR VM with independent SSA verifier), `ssi_mvcc_engine` (Cahill Serializable Snapshot Isolation with `SIREAD` key/range/index locks, Fekete 3-txn read-only anomaly, savepoints, CRC32-framed WAL recovery, and concurrency tests that fail global locking), `cdcl_euf_smt` (2-watched-literal 1-UIP CDCL SAT + incremental Congruence Closure with minimal `explain()` + `CDCL(T)` EUF solver with backjump & theory-learning killers), `dist_ledger_100k` (19-file ~100K-token distributed event-sourced ledger with 8 interacting cross-file bugs and scattered normative invariants at 5%, 30%, 60%, and 95% depth, starter passes smoke and scores 3/20 hidden).
   - Purpose: Built to find the real ceiling past Hardcore (76/76) and Overnight (60/60) with zero memorized tables and zero external packages.
   - Results: `../results/swarm_board/frontier_extreme_results.json` (`gvs5h-nano-swarm32k` 80/80 in 168.3m and `gvs5h-swift-swarm32k` 78/80 in 139.8m vs blind `claude-opus-5.5-high` 80/80 in 11.8m, `claude-sonnet-5.5-high` 80/80 in 22.6m, and `claude-haiku-5.5-high` 73/80 in 18.2m).

## Frontier Extreme Summary (Suite 6, 80 Hidden Assertions)

| Preset | Model / Mode | `dist_ledger_100k` (20) | `ssa_opt` (20) | `ssi_mvcc` (20) | `cdcl_euf_smt` (20) | Total (80) | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **`claude-opus-5.5-high`** *(cloud ref)* | Claude Opus 5.5 `high` blind baseline | **20/20** | **20/20** | **20/20** | **20/20** | **80/80 (100.0%)** | **11.8m** |
| **`claude-sonnet-5.5-high`** *(cloud ref)* | Claude Sonnet 5.5 `high` blind baseline | **20/20** | **20/20** | **20/20** | **20/20** | **80/80 (100.0%)** | **22.6m** |
| **`gvs5h-nano-swarm32k`** | Local Mistral 5 Nano 95B-A7B MXFP4 (`basalt-0100-ada1`) + 5-peer 32K test swarm | **20/20** | **20/20** | **20/20** | **20/20** | **80/80 (100.0%)** | 168.3m |
| **`gvs5h-swift-swarm32k`** | Local Swift 1.5 125B (2-rd) + 5-peer 32K test swarm | **20/20** | **20/20** | **19/20** | **19/20** | **78/80 (97.5%)** | 139.8m |
| **`claude-haiku-5.5-high`** *(cloud ref)* | Claude Haiku 5.5 `high` blind baseline | **20/20** | **20/20** | 13/20 | **20/20** | **73/80 (91.2%)** | 18.2m |

*Local `gvs5h-nano-swarm32k` (`mistral5-nano` 95B-A7B OpenUncensored MXFP4 + 5-peer 32K test swarm) hit 80/80 (100.0%) in 168.3m (844.5K comp. tokens), tying Opus 5.5 and Sonnet 5.5 locally. Local `gvs5h-swift-swarm32k` reached 78/80 after adding native `write_file`/`edit_file` in python mode, Round 2 sandbox seeding + `_peer_audit/` staging, and unlimited advancing turns with 4-round stall detection.*

## Overnight Ultra-Hard & Long-Context 5-Way Summary (80 Hidden Assertions)

| Preset | Model / Mode | repo_70k (20) | hm_type (20) | raft (20) | Clean/60 | hpack* (20) | Raw/80 | Time | Comp. Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`swift-solo`** | **Swift 1.5 125B solo (`xhigh`)** | **20/20** | **20/20** | **20/20** | **60/60 (100%)** | 0/20 | 60/80 | **28.2m** | **257.1K** |
| **`gvs5h-swift-swarm32k`** | **Swift 1.5 GVS5H (2-rd) + PS5 5-peer 32K test swarm** | **20/20** | **20/20** | **20/20** | **60/60 (100%)** | 0/20 | 60/80 | 56.4m | 634.0K |
| `gvs5h-swift` *(retired)* | Swift 1.5 faithful GVS5H (4-rd solo audit) | 20/20 | 19/20 | 20/20 | 59/60 (98.3%) | 0/20 | 59/80 | 109.6m | 857.7K |
| `gvs5h-qwen4-256k-board` | All-Qwen4 35B GVS5H + >=256K 3-peer test board | 20/20 | 14/20 | 20/20 | 54/60 (90.0%) | 0/20 | 54/80 | 34.8m | 730.0K |
| `swift-2x128k-board` | 2x Swift 1.5 128K + M5 Pro 1M + 3080 256K board | 20/20 | 10/20 | 15/20 | 45/60 (75.0%) | 20/20* | 65/80 | 72.9m | 1061.0K |

*Notes on Suite 5: On `http2_hpack`, `swift-2x128k-board` `agent-2` fetched PyPI `hpack`'s 257-code RFC 7541 Appendix B Huffman table into `/tmp/hpdl`, while the 4 single-coder presets exhausted tool rounds trying to recall the 257 binary codes from memory. On `swift-2x128k-board`, faster 35B board peers (`agent-3` M5 Pro / `agent-4` 3080) passed smoke early and were picked as winners over the two 125B peers on `hm_typecheck` and `raft_consensus`.*

## Hardcore 12-Way Summary (76 Hidden Assertions)

| Preset | Model / Mode | jsonpath (20) | rrule (18) | sql_3vl (20) | patch (18) | Total (76) | Time | Comp. Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `home-race` | Qwen4 35B parallel race | 6/20 | 16/18 | 8/20 | 15/18 | 45/76 (59.2%) | 13.4m | 311.5K |
| `home-board` *(retired)* | Qwen4 35B 4-peer board | 7/20 | 16/18 | 16/20 | 13/18 | 52/76 (68.4%) | 27.1m | 676.5K |
| `apex-swift` *(retired)* | Swift 1.5 cascade (35B fast race) | 7/20 | 17/18 | 19/20 | 16/18 | 59/76 (77.6%) | 14.4m | 244.0K |
| `apex-multi` | Qwen4 35B GVS5H plan + ledger (fast) | 14/20 | 17/18 | 15/20 | 14/18 | 60/76 (78.9%) | 9.6m | 140.6K |
| `gvs5h-qwen4` *(retired)* | Qwen4 35B faithful GVS5H (4-rd audit) | 8/20 | 16/18 | 19/20 | 17/18 | 60/76 (78.9%) | 49.1m | 819.2K |
| `swift-solo` | Swift 1.5 125B solo (`xhigh`) | 18/20 | 18/18 | 19/20 | 18/18 | 73/76 (96.1%) | 21.3m | 192.4K |
| `apex-board` *(retired)* | Swift 1.5 lead + 35B 64K peer board | 18/20 | 18/18 | 20/20 | 18/18 | 74/76 (97.4%) | 53.9m | 683.0K |
| `gvs5h-swift-board` | Swift 1.5 GVS5H (2-rd) + 3-peer 64K test board | 18/20 | 18/18 | 20/20 | 18/18 | 74/76 (97.4%) | 41.7m | 404.4K |
| **`gvs5h-nano-swarm32k`** | **Mistral 5 Nano 95B-A7B MXFP4 (2-rd) + 5-peer 32K test swarm** | **20/20** | **18/18** | 19/20 | **18/18** | **75/76 (98.7%)** | 110.1m | 651.3K |
| `gvs5h-swift` *(retired)* | Swift 1.5 faithful GVS5H (4-rd solo audit) | 20/20 | 18/18 | 20/20 | 18/18 | 76/76 (100.0%) | 96.2m | 770.4K |
| **`nano-solo`** | **Mistral 5 Nano 95B-A7B MXFP4 solo (mixed Basalt 0.9.0/0.10.0)** | **20/20** | **18/18** | **20/20** | **18/18** | **76/76 (100.0%)** | **55.3m** | **328.3K** |
| **`gvs5h-swift-swarm32k`** | **Swift 1.5 GVS5H (2-rd) + PS5 5-peer 32K test swarm** | **20/20** | **18/18** | **20/20** | **18/18** | **76/76 (100.0%)** | **37.2m** | **428.1K** |
| **`claude-opus-5.5-high`** *(cloud ref)* | **Claude Opus 5.5 `high` blind baseline (Claude sub)** | **20/20** | **18/18** | **20/20** | **18/18** | **76/76 (100.0%)** | **11.1m** | **cloud** |

*Takeaway: Mistral 5 Nano beats Swift 1.5 on Suite 6 (80/80 vs 78/80) and solo Suite 4 (76/76 vs 73/76), making it the recommended new apex tier. On Suite 4, `gvs5h-nano-swarm32k` missed only `correlated_scalar_subquery_where` in `sql_3vl` (75/76 = 98.7%).*

## Running

Run with your `gvs5h-local` virtualenv active:

```bash
python eval/swarm_board/ab_5task_bench.py
python eval/swarm_board/accuracy_hidden_bench.py
python eval/swarm_board/hardcore_4task_bench.py gvs5h-swift-swarm32k swift-solo apex-multi
python eval/swarm_board/overnight_ultrahard_bench.py
python eval/swarm_board/frontier_extreme_bench.py swift-solo gvs5h-swift-swarm32k gvs5h-swift-board swift-2x128k-board gvs5h-qwen4-256k-board
```

Open `eval/results/swarm_board/all_benchmarks_dashboard.html` in a browser for the full interactive HTML version of the chart.
