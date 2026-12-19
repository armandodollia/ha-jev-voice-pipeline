# GVS5H Swarm Board & Accuracy Benchmarks

![GVS5H Complete Benchmark Campaign](../../docs/assets/gvs5h-swarm-board-benchmarks.png)

This folder contains the three runnable benchmark suites used to evaluate GVS5H orchestration modes (`home-race`, `home-board`, `apex-multi`, `apex-swift`, `swift-solo`, and `apex-board`) across the local 4-machine cluster (RTX 4090, Apple M5 Pro, RTX 3080, PS5 `jev-decision`).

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
   - Results: `../results/swarm_board/hardcore_4task_6way_results.json`

## Hardcore 6-Way Summary (76 Hidden Assertions)

| Preset | Model / Mode | jsonpath (20) | rrule (18) | sql_3vl (20) | patch (18) | Total (76) | Time | Comp. Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `home-race` | Qwen4 35B parallel race | 6/20 | 16/18 | 8/20 | 15/18 | 45/76 (59.2%) | 13.4m | 311.5K |
| `home-board` | Qwen4 35B 4-peer board | 7/20 | 16/18 | 16/20 | 13/18 | 52/76 (68.4%) | 27.1m | 676.5K |
| `apex-swift` | Swift 1.5 cascade (35B fast race) | 7/20 | 17/18 | 19/20 | 16/18 | 59/76 (77.6%) | 14.4m | 244.0K |
| `apex-multi` | Qwen4 35B GVS5H plan + ledger | 14/20 | 17/18 | 15/20 | 14/18 | 60/76 (78.9%) | 9.6m | 140.6K |
| `swift-solo` | Swift 1.5 125B solo (`xhigh`) | 18/20 | 18/18 | 19/20 | 18/18 | 73/76 (96.1%) | 21.3m | 192.4K |
| `apex-board` | Swift 1.5 lead + 35B peer board | 18/20 | 18/18 | 20/20 | 18/18 | 74/76 (97.4%) | 53.9m | 683.0K |

## Running

Run with your `gvs5h-local` virtualenv active:

```bash
python eval/swarm_board/ab_5task_bench.py
python eval/swarm_board/accuracy_hidden_bench.py
python eval/swarm_board/hardcore_4task_bench.py swift-solo apex-multi home-board
```

Open `eval/results/swarm_board/all_benchmarks_dashboard.html` in a browser for the full interactive HTML version of the chart.
