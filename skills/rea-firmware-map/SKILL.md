---
name: rea-firmware-map
description: >-
  Run an end-to-end firmware reverse-engineering, byte-exact source rebuild,
  and behavioral verification campaign using REA/Ghidra plus the `local-gpu-batch`
  skill across the local 3-GPU GVS5H pool (up to 32 arms: 22x RTX 4090 +
  2x M5 Pro Splash + 8x RTX 3080 Strata). Minimizes wall-clock time
  and cloud token usage from raw encrypted update binary through 100% byte-exact
  package rebuild and Unicorn-verified semantic mapping. USE FOR: "map this
  firmware with REA", "reverse engineer firmware", "byte-exact firmware rebuild",
  or starting/continuing a full REA firmware mapping repo.
---

# REA Firmware Mapping (Local GPU-Backed)

Run a complete firmware mapping and byte-exact rebuild campaign from a stock firmware binary while keeping frontier cloud context small and offloading mechanical reassembly and emulator verification to the local 3-GPU GVS5H pool (auto-scaling up to **32 arms** on `cascade-32` with 22x RTX 4090 `32K` + 2x M5 Pro Splash `1.8.1` + 8x RTX 3080 `16K` Strata, **28 arms** on `cascade-28-32k` at `32K`/`64K`, or **8 arms** on `cascade-8` at `256K`, plus PS5 `jev-decision` with 4090 fallback).

Always pair this skill with **`local-gpu-batch`** (`~/.agents/skills/local-gpu-batch/SKILL.md`) for batch sizing, `--max-iters 2` to `3` fast-fail rules, zero-swap preset discipline, and autonomous multi-wave driving.

Load the reference matching your current phase:
- Phase 0 to 2 (stock manifest, Ghidra/REA setup quirks, analysis ELFs, whole-image byte ledger): [references/bootstrap-and-ledgers.md](./references/bootstrap-and-ledgers.md)
- Phase 3 to 5 (deterministic filter, GPU rebuild batches, encrypted package selftest, GPU behavioral replay waves, hard-queue escalation): [references/gpu-rebuild-and-verify.md](./references/gpu-rebuild-and-verify.md)

## Two explicit completion bars

Track both bars separately in `work/inventory.md` and `work/firmware_rebuild.md` so progress is never ambiguous:

1. **Byte-exact rebuild bar (0 open build gaps):** Every byte of every decoded module builds from tracked source (`.S`, `.csv`, `.py`, uniform-fill manifest) with zero raw stock byte copies, matches the stock SHA-256 in `work/modules.json`, and repacks into an encrypted update file `cmp`-identical to stock.
2. **Semantic inventory bar:** Every baseline unclassified byte is either verified in `work/reviewed_regions.tsv` with reproducible proof (disassembly, Unicorn replay, or hardware test) or explicitly documented as open-consumer storage (never invent callers or semantics).

## End-to-end workflow (6 phases)

### Phase 0: Lock stock inputs and repo layout (frontier, once)
- Keep stock firmware files read-only in a sibling/ignored directory and record exact filenames, byte sizes, SHA-256 hashes, load bases, and endianness in `work/modules.json`.
- Separate tracked ledgers (`work/modules.json`, `rebuild/fragments.json`, `work/reviewed_regions.tsv`, `work/inventory.md`, `work/address_index.md`, `work/<device>_firmware_map.md`) from untracked build/GPU state (`.local/` for manifests, checkpoints, ELFs, and coverage JSON, and `local/projects/` for Ghidra `.gpr` files).

### Phase 1: Bootstrap boot map, analysis ELFs, and REA/Ghidra baseline (frontier, once)
- Trace reset vectors, boot copy/scatter tables, and embedded co-processor images first (static Capstone + targeted REA queries).
- Build local analysis ELFs that materialize ROM plus scatter-copied RAM aliases and correct endianness/ISA state before full Ghidra headless import.
- Export the baseline Ghidra listing (`functions.tsv`, `listing.tsv`) and run `scripts/inventory_coverage.py` to generate the whole-image byte ledger and maximal `.local/inventory/<MOD>/unclassified-gaps.tsv`.
- **Rule:** Never run Ghidra or REA inside per-task GPU `verify_cmd` loops. Use Ghidra/REA for baseline listing and targeted decompilation only.

### Phase 2: Deterministic sweep before touching GPUs (0 GPU, 0 cloud tokens)
- Close large uniform fills (`>= 256 B` and `< 256 B` `0x00`/`0xFF` runs), structured assets (strings, UI bitmaps/PNG/JPEG, font packs), code-section alignment pads (`<= 16 B` `0x00` or NOP), mechanically provable PC-relative literal pools, ARM/Thumb interworking veneers (`bx pc; nop; ldr pc, [pc, #-4]`), `tbb`/`tbh` switch jump tables, and 1 to 3 byte leading zero pads hiding aligned Thumb code with deterministic Python builders and verifiers first.
- Verify every deterministic builder against stock before moving to GPUs. When re-running deterministic auditors after later code waves expose new pads or literals, merge new spans into the cumulative export TSV rather than overwriting earlier verified rows.
- **Mid-campaign promotion to 1-shot deterministic verifiers:** As soon as any shard proves a self-describing container (such as a multi-language localization arena or an embedded Wi-Fi or codec firmware archive), stop spending tokens on that range and write a 1-shot deterministic Python verifier script.

### Phase 3: Byte-exact source rebuild via `local-gpu-batch`
- Pack open rebuild gaps into non-overlapping clusters sized to **100 to 160 instructions (<= 800 B)** per task (prevents 35B output truncation). Pre-split TBB/TBH jump tables, pre-compute PC-relative offsets and literal readers, and attach 1 working `.S`/`.csv` example.
- Give each task a fast (<3s) byte-exact `verify_cmd` (`clang` + `llvm-objcopy` + exact stock comparison printing first mismatching VA/hex).
- Drain waves on `auto` (which picks **`cascade-32`** 32-slot 16K when PS5 classifies `tool_mode=none` or `GVS5H_WORKER_TOOLS=0` is set and prompt + context <= 20K chars, **`cascade-28-32k`** 28-slot 32K/64K <= 56K chars using `run_python` across all 3 short-think Qwen4 nodes, or **`cascade-8`** 8-slot 256K > 56K chars, with explicit `cascade-12`/`swarm-12`/`3080-micro`/`3080-swarm`/`mbp-swarm`/`mbp-micro` also supported) with `--max-iters 2` or `3` and `--checkpoint`, merge passing recipes via a single-writer merger into `rebuild/fragments.json` and `work/reviewed_regions.tsv`, and batch-retry `.local/hard_queue.jsonl` in ONE pass on `apex-single` (125B).
- Once open rebuild gaps hit 0, run full `--assemble --compare-stock` on every module and verify the repacked encrypted update package passes `cmp` against stock.

For one hard case, `swarm-parallel` uses three perspectives on the 4090. For daily/zero-swap runs on 4090 `home`, use `daily`, `home-race`, `home-split`, or `home-cascade`. The 125B model `qwen3.8-flash-next` has **256K** tokens per slot. Choose `apex-single` for one solver, `apex-multi` for multiple roles, `apex-cascade` for 1x 125B single-shot racing a 4-slot fast pool -> 125B + 4-slot multiagent escalation, or `apex-het` for 4090 planning with M5 Pro workers. See [the full preset guide](../local-gvs5h/SKILL.md) for slot limits and cutoff models.

### Phase 4: Behavioral inventory mapping via `local-gpu-batch`
- Run the deterministic gap auditor (`audit_*_deterministic_gaps.py`) first to clear `<256 B` fills, alignment pads, and proven PC-relative literal pools in seconds.
- Build a shared emulator harness (`scripts/*_replay_harness.py`, e.g., `ClusterReplay`) that auto-maps RAM/MMIO/scatter-copied pages, enables VFP/NEON (`CPACR` + `FPEXC.EN`) for graphics/codec routines, separates external `BL` calls (`stubs=`) from external `B` tail-jumps (`stop_at=`), uses native ARM `bx lr` stubs for Thumb-to-ARM `blx` veneers so Unicorn returns cleanly back to Thumb mode, accepts both ROM and copied-RAM VAs in `check_capstone_ranges`, and runs 4-fixture live stock Unicorn `probe_entries()` during packing.
- Pack remaining unclassified code windows by covering source file into **<= 900 to 1,100 B / <= 6 gap** clusters (folding nearby `<32 B` same-file slivers), excluding pure data-table rebuild scripts (`NON_THUMB_DATA_SOURCES`), in-flight manifests, and `.local/hard_queue.jsonl`.
- Embed the observed live probe traces and exact `trace_window=(win_lo, win_hi)` (RAM-mapped for copied code) directly in each prompt so workers bind assertions strictly to real observed traces instead of guessing fixtures.
- Validate with a dedicated `--check-cluster` subcommand using interval-union coverage so overlapping spans cannot inflate coverage.
- Run an autonomous daemonized multi-wave driver (`run_gvs5h_inv_waves.py`, `--max-iters 2` or `3`, 10 to 15 min `schedule` check-ins, single-writer merge, failed temp-file cleanup, exact-path commits) so the frontier agent reads only 1 summary line per wave.

### Phase 5: Hard-queue triage, final zero-LLM tail sweeps, and open-storage audit
- Inspect only the 200-char failure tails in `.local/hard_queue.jsonl`:
  - Fix shared harness/packer bugs, archive/clear `.local/hard_queue.jsonl`, and re-pack fresh on `cascade-12` (or `cascade-8` for >32K prompts, 0 swaps).
  - Batch genuine hard tasks into ONE `apex-single` (125B `qwen3.8-flash-next`, **256K/slot**) or `apex-cascade` pass (or a single on-demand cloud escalation shard per `hybrid-gpu-cloud-batch`). For single large-context whole-subsystem reviews (>32K total tokens/slot), route directly to 4090 `qwen4-35b-a3b` (1M/slot) or a pinned `home-1m` 4090 slot (remembering pooled `home-1m` mixes 1M 4090 and 256K M5 Pro slots, so >256K reviews must target `qwen4-35b-a3b` directly).
- After code waves finish, run one final deterministic Unicorn sweep over any remaining ARM/Thumb veneers, `tbb`/`tbh` tables, leading odd-address zero pads (exposing aligned Thumb bodies), and standalone 2-byte Thumb control-flow tails (`bx lr`, `b #target`, `pop {..., pc}`, `nop`) strictly inside code regions.
- **Tiered `.rodata` and residual sweeps:** After 2 to 4 KB probe data shards validate a table pattern, escalate to 110 to 534 KB macro-family shards and `_gaps.tsv`-backed full address-band residual sweeps instead of inlining thousands of gaps into JSONL (this closed ~3.8 MB on K-1 in ~35 min at 100% pass rate).
- **Whole-image open-consumer resolution pass:** Close remaining open-consumer `.rodata` spans with a whole-image ROM+RAM 32-bit pointer, `movw`/`movt`, `adr`, and base+offset consumer scan that separates Unicorn-verified indirect consumers from provably dead or linker-orphaned bytes. Never accept a blanket boot-shadow `memcpy` as semantic consumer proof: register only genuinely consumer-verified spans and document remaining open-consumer storage honestly.
- **Single-worker deterministic pipeline builders for deep passes:** For post-0-gap symbol reconstruction (`a-symbols.csv` / `b-symbols.csv`) and embedded coprocessor disassembly (for example ARM9 Wi-Fi or FR80/FR81S codec images), spend one worker call building reusable deterministic scripts instead of fanning out per-function shards.
- Re-run `scripts/inventory_coverage.py`, `scripts/rebuild_firmware.py --assemble --compare-stock`, and the encrypted package repack + `cmp` check, then update `work/inventory.md`, `work/firmware_rebuild.md`, `work/address_index.md`, and `work/<device>_firmware_map.md`.
> **4090 slot count (Dec 2026 sweep):** Basalt runs `max-running: 22`. More concurrent requests than that slow the 4090 (30 slots: -32% e2e on ~7K-token prompts; 22 arms on a 28-slot engine: -21%). `auto` picks `cascade-fast-22` (22x 4090 + 2x M5 + 8x 3080, `fast_effort: minimal`, no gate). Pools and the auto table live in `presets.json` on the Deck, which every machine fetches (`/v1/gvs5h/presets`, cached, local fallback when the Deck is unreachable). A 3080/M5 arm whose fast attempt fails hands the task to the next free 4090 slot and moves on for verified compact batches, `cascade-32` (same pool, medium effort, PS5 gate) for unverified compact ones, `cascade-28-32k` for <= 32K contexts and `cascade-8` above that.
> **M5 Pro (Dec 2026):** Splash runs the `1m` profile (1 lane x 1M, ~117 tok/s) for every M5 name (`qwen4-m5-pro`, `-1m`, `-micro`, `-swarm`, `-512k`), so batches never swap it. A second lane (`512x2`, manual only) waits 14 to 34 s for a memory claim and adds no throughput because the M5 streams most experts from SSD.

