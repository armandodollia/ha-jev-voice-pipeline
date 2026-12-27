# Phase 3 to 5: GPU Rebuild Batches, Package Verification, and Behavioral Mapping

Reference guide for running the mechanical rebuild and behavioral verification phases across the local 3-GPU GVS5H pool (auto-scaling up to 41 arms: 32x `home-batch` / 22x `home` RTX 4090 Basalt `0.11.0-ada.3` + 1x Apple M5 Pro Splash `1.8.1` + 8x RTX 3080 64GB Strata `v0.2.37`) using `local-gpu-batch`.

## 1. Phase 3: Byte-exact source rebuild via `local-gpu-batch`

### Packing rules for assembly rebuild gaps
- **Cap task size to 100 to 160 instructions (<= 800 B):** Larger assembly clusters (270 to 470 instructions) trigger 35B output-token truncation on `cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`. Keeping per-slot **input + output** cleanly under 16K tokens (with `GVS5H_WORKER_TOOLS=0` or PS5 `tool_mode=none`, `<= 20K` prompt + context chars) unlocks all **31 arms** (`cascade-fast-22` / `cascade-32`, 99.8% pass across 5,006 real firmware clusters), while `<= 56K` chars or tools on unlocks **27 arms** (`cascade-28-32k`). Split oversized gaps cleanly at Capstone instruction boundaries before launching.
- **Pre-split data inside code windows:** Run a deterministic scan before packing:
  - Detect `tbb`/`tbh` jump tables and separate table bytes from surrounding instructions.
  - Run a PC-relative literal reader scan (`find_pc_rel_readers`) ahead of every gap so literal-pool prefixes are labeled up front.
  - Pre-compute exact PC-relative branch offsets and stock 32-bit pointer references (`find_pointer_refs`).
  - Flag assembler syntax traps explicitly in the context header (for example, `subw r9, ...` instead of `subw sb, ...`, `.syntax unified`, exact `.thumb` vs `.arm` mode).
- **Fast byte-exact `verify_cmd` (<3s):**
  - Assemble `.S` with `clang` + `llvm-objcopy` and compare every emitted sub-section byte-for-byte against stock `Image` offsets.
  - On mismatch, print the exact first mismatching VA, expected hex, and actual hex so local retries fix the exact instruction on iteration 2.
- **Single-writer merge:**
  - Local workers emit only their per-gap files (`rebuild/module_<m>/<id>.S`, `.csv`, `scripts/<m>_<id>_rebuild.py`, `work/module_<m>_<id>.md`).
  - The merger (`scripts/merge_gvs5h_batch.py --mode rebuild`) re-runs each task's `verify_cmd`, registers passing recipes in `rebuild/fragments.json`, appends rows to `work/reviewed_regions.tsv`, and moves failures to `.local/hard_queue.jsonl`.

### Full module + encrypted package verification gate
Once `scripts/rebuild_firmware.py --list-gaps` reports 0 open intervals across all modules:
1. Run `scripts/rebuild_firmware.py --assemble --compare-stock` and verify exact byte count and SHA-256 for every decoded module against `work/modules.json`.
2. Run the encrypted update repack selftest using the source-rebuilt modules directory (not stock decoded modules) and verify `cmp` reports 0 differences against the original encrypted update package (checking header, directory, module CRCs, package CRC, trailer, and `decrypt(repack) == plaintext`).
3. Commit this milestone and update `work/firmware_rebuild.md` and `work/<device>_firmware_map.md` before starting Phase 4.

## 2. Phase 4: Behavioral inventory mapping via `local-gpu-batch`

### Step A: Deterministic sweep first
Run a deterministic gap auditor (like `scripts/audit_b_deterministic_gaps.py`) before spending GPU time:
- Closes `<256 B` uniform-fill manifest spans, `<= 16 B` zero/NOP alignment pads inside `.S` files, and proven PC-relative literal pools in ~1 second.
- Reports remaining `.py`-rebuilt data gaps by script so you can inspect them per doc without auto-marking open-consumer storage.

### Step B: Shared Unicorn replay harness (`ClusterReplay`) and live probe packing
Before launching behavioral waves, build one shared replay harness (`scripts/b_replay_harness.py` or equivalent) so worker scripts stay 50 to 100 lines and avoid repetitive Unicorn boilerplate bugs:
- **Auto-map RAM, MMIO, and copied-RAM pages on demand:** Hook `UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED | UC_HOOK_MEM_FETCH_UNMAPPED` for valid RAM/MMIO/copied-RAM ranges (rejecting wild NULL/high faults), and populate scatter-copy ROM backing bytes whenever a copied-RAM page is first mapped.
- **Enable VFP/NEON in `__init__`:** Write `UC_ARM_REG_C1_C0_2 = 0xF00000` and `UC_ARM_REG_FPEXC = 0x40000000` by default. Without this, copied-RAM graphics, PNG, and codec routines immediately fault with `UC_ERR_INSN_INVALID` on `vpush`/`vldr`/`vmov.f32`.
- **Separate external `BL` calls (`stubs=`) from external `B` tail-jumps (`stop_at=`):** Stopping cleanly on external `B` targets prevents infinite loops when a shared epilogue is entered after a prior `BL` overwrote `LR`.
- **Ergonomic return and decode helpers:** Return an `AttrDict` exposing both `.returned` and `.ok` (and dict access `res['r0']` / `res.r0`) so workers never fail on minor API variations. Make `check_capstone_ranges(image, ranges)` accept both ROM VAs and copied-RAM VAs (resolving copied-RAM spans through `image.copies` when `s < image.base`).
- **Pre-compute 4-fixture live stock probes (`probe_entries`) during packing:** Run the packer with the Unicorn-enabled Python venv so it probes each candidate entry across 4 diverse fixtures (`r0=0/1/SCRATCH`, `stubs=0/1`) and writes the exact observed `returned`, `end_pc`, `r0`, `insns`, `call_addrs`, `writes`, and `err` straight into `.local/gvs5h_ctx/<batch>/<slug>.md`. Pin the exact `trace_window=(win_lo, win_hi)` (mapped via `rom_to_ram` for copied-RAM clusters) in the prompt and forbid workers from inventing unprobed custom fixtures.

### Step C: File-level cluster packing and data-source exclusion
Do NOT run 1 tiny gap per GPU task when thousands of small gaps remain. Cluster neighboring gaps by covering source file:
- **Cluster budget:** `--max-cluster-bytes 900` to `1100`, `--max-gaps 5` or `6`, starting at `--min-gap-bytes 32` (`.S` files first), then a second pass with `--include-non-asm --min-gap-bytes 16` (and down to `4 B` for small code stubs) while folding nearby slivers within 64 bytes.
- **Exclude pure data-table scripts (`NON_THUMB_DATA_SOURCES`):** When enabling `--include-non-asm`, explicitly exclude data-only rebuild scripts (such as parameter tables, rectangle/label tables, ARM32-only boot files, and copied data windows) so zero-padded data tables that disassemble as `movs r0, r0` are never sent to Thumb Unicorn workers.
- **Collision protection:** Always pass `--exclude-manifests` for any in-flight wave and `--exclude-hard-queue .local/hard_queue.jsonl` (and skip any cluster whose `exports/b-<slug>-reviewed.tsv` already exists on disk).
- **Pre-extracted context:** Candidate function prologues, 32-bit stock pointer refs, external `BL` and `B` targets annotated from `work/address_index.md`, referenced RAM pages, nearby reviewed regions, and the 4-fixture live probe traces.
- **Strict `--check-cluster` validation (zero shell quoting):**
  - Call `python -B scripts/pack_gvs5h_file_clusters.py --check-cluster <slug> --ranges 0x...:0x...,...` inside `verify_cmd`.
  - Validate interval-union coverage (merge overlapping spans before summing so duplicate rows cannot fake 70%+ coverage), exact `evidence` filename, non-empty `class`, uppercase module match, and cluster bounds.
  - Smoke-test `--check-cluster` on one valid input and two invalid inputs (overlap cheat + wrong evidence) before firing GPUs.

### Step D: Autonomous multi-wave execution
Run the resumable wave driver (`scripts/run_gvs5h_inv_waves.py`) as a background daemon (`IsDaemon: true`, logging to `.local/inv_waves_daemon.log`) with 10 to 15 minute `schedule` check-ins so you never hit a 30-minute silent-wait cutoff:
- **Preset and retry budget:** Use `--preset auto` (picks **`cascade-batch-32`** 41-arm bulk, **`cascade-fast-22`** 31-arm verified compact `<= 20K` chars tools off with `--wave-size 62`, **`cascade-32`** 31-arm unverified `<= 20K` chars with `--wave-size 62`, **`cascade-28-32k`** 27-arm 32K with `--wave-size 54`, or **`cascade-8`** 7-arm 256K with `--wave-size 14`) with **`--max-iters 2` or `3`** passed on the CLI (never hardcoded in JSONL). Explicit **`offload-batch-16k`** (9 arms), **`offload-batch-32k`** (5 arms), **`3080-micro`** (8x 16K), **`3080-swarm`** (4x 32K), **`3080-only`** (`1x 1M` default on 64GB 3080), or **`mbp-1m`** (1x M5 Pro 1M) leave the 4090 completely free, and direct `qwen4-35b-a3b` (1M/slot) or `gvs5h-qwen4-256k-board` (all-35B `>=256K` board, 0 swap) handles single large-context reviews. Passing 35B tasks with live probes routinely hit **94 to 100% pass rates** per wave (and 99.8% across 5,006 real firmware clusters on `cascade-fast-22`).
- **Per-wave loop:** `inventory_coverage.py` refresh -> file-cluster pack (using Unicorn venv for probes) -> `gvs5h-batch` with `--checkpoint` -> single-writer re-verify & merge -> delete failed tasks' untracked outputs -> exact-path `git add` + commit -> write 1 summary line to `.local/inv_waves_status.json`.
- **Stop-on-zero guard:** Halt the loop automatically if a wave scores 0 passes so a broken prompt never burns hours.

## 3. Phase 5: Hard-queue triage, final deterministic sweeps, and open-data xref audit

After code waves finish:
1. Read ONLY `.local/inv_waves_status.json` and the last 200 chars of `verify.output` for failed tasks in `.local/hard_queue.jsonl` (never load raw transcripts into cloud context).
2. **Triage by failure class:**
   - **Shared harness/packer error (2+ tasks):** Fix `b_replay_harness.py` (takes effect live on the next verify) or `pack_gvs5h_file_clusters.py`, archive/clear `.local/hard_queue.jsonl`, and re-pack those clusters fresh on `auto` (`cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`, 0 weight swaps).
   - **Genuine hard tasks:** Batch verified tasks into ONE `--preset nano-solo` pass (Mistral 5 Nano 95B Unbound MXFP4 `mistral5-nano` **512K fast / auto-1M** `xhigh`/`max`, auto-escalates to `gvs5h-nano-swarm32k` on verify fail, 1 weight swap), use **`cascade-glimmer-8`** / **`glimmer-solo`** (151/152 Suite 4 across 2 runs in 18.2m avg, 8x 512K) for fast wave-2 mid-tier hard queues, use **`gvs5h-nano-swarm32k`** (`<= 120K` chars) or **`gvs5h-nano-board`** (`> 120K` chars) or **`gvs5h-nano-audit`** (cross-family 3080 Qwen4 256K white-box auditor, 32K cap) for weak-verify/spec-heavy failures, use **`gvs5h-qwen4-256k-board`** or **`swarm-board-32k`** for zero-swap 35B rescue, or run a single on-demand cloud escalation shard (per `hybrid-gpu-cloud-batch`). Keep `gvs5h-overnight` (DeepSeek `EXL3 2.28bpw`, `supports_tools: false`) strictly opt-in and never for autonomous tool-calling waves. For single large-context reviews (`> 32K` total tokens/slot), route directly to `qwen4-35b-a3b` (1M/slot), `gvs5h-qwen4-256k-board`, or `mbp-1m` (1x M5 Pro 1M standalone).
3. **Final zero-LLM sweeps (recover remaining code tails in seconds):**
   - Run `scripts/verify_b_veneers_and_tbb.py` (or equivalent) to Unicorn-verify ARM/Thumb interworking veneers, verify `tbb`/`tbh` switch jump tables, and close 1 to 3 byte leading zero pads at odd addresses (which immediately unlocks aligned Thumb routines hidden behind NUL-terminated strings or odd-length `tbb` tables).
   - Run `scripts/verify_b_final_thumb_tails.py` (or equivalent) to batch-Unicorn-verify standalone 2-byte Thumb control-flow tails (`bx lr`, `b #target`, `pop {..., pc}`, `nop`) strictly inside code regions.
   - Re-run `audit_*_deterministic_gaps.py` cumulatively for any newly exposed pads/literals (merging into the cumulative export TSV rather than overwriting).
4. **Pre-indexed ROM+RAM reverse xref audit for remaining data tables:**
   - Run a fast whole-image Python scan (`scripts/pack_sol_data_xrefs.py` or equivalent) indexing every 4-byte-aligned 32-bit ROM/RAM pointer and Thumb-2 `movw`/`movt` pair targeting either the ROM VA or copied RAM VA (`B_SCATTER` + late copy) of each remaining data family, dumping surrounding `ldr` reader disassembly into compact per-family context files.
   - Audit per family under strict evidence rules: reject blanket boot-shadow `memcpy` claims (bulk copy != semantic field reader), register only genuinely proven consumer spans, and explicitly catalog remaining open-consumer storage in `work/inventory.md`.
5. **Final regression gate:** Re-run `scripts/inventory_coverage.py`, `scripts/rebuild_firmware.py --assemble --compare-stock`, and the encrypted package `repack_firmware.py --selftest` + `cmp` check, then update `work/inventory.md`, `work/address_index.md`, and `work/<device>_firmware_map.md`.
