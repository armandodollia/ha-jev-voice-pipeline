---
name: rea-firmware-map
description: >-
  Run an end-to-end firmware reverse-engineering, byte-exact source rebuild,
  and behavioral verification campaign using REA/Ghidra plus the `local-gpu-batch`
  skill across the local 3-GPU GVS5H pool (up to 31 arms: 22x RTX 4090 +
  1x Apple M5 Pro Splash + 8x RTX 3080 Strata). Minimizes wall-clock time
  and cloud token usage from raw encrypted update binary through 100% byte-exact
  package rebuild and Unicorn-verified semantic mapping. USE FOR: "map this
  firmware with REA", "reverse engineer firmware", "byte-exact firmware rebuild",
  or starting/continuing a full REA firmware mapping repo.
---

# REA Firmware Mapping (Local GPU-Backed)

Run a complete firmware mapping and byte-exact rebuild campaign from a stock firmware binary while keeping frontier cloud context small and offloading mechanical reassembly and emulator verification to the local 3-GPU GVS5H pool (presets served from Steam Deck `GET /v1/gvs5h/presets`, auto-scaling across **31 arms** on `cascade-fast-22` / `cascade-32` with 22x RTX 4090 CachyOS Basalt `0.10.0` `max-running: 22` @ 247 t/s single / 820+ tok/s + 1x Apple M5 Pro Splash `1.8.1` `1m` `nvfp4` @ 93.8 to 116.7 tok/s + 8x RTX 3080 64GB Strata `v0.2.37` `16K` @ 167+ tok/s, **27 arms** on `cascade-28-32k` at `32K`, **7 arms** on `cascade-8` at `256K`, or wave-2 **Muse Glimmer 1.5** `cascade-glimmer-8` / `cascade-glimmer-22` for harder RE functions, plus PS5 `jev-decision`).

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
- Drain waves on `auto` (picks **`cascade-fast-22`** 31-arm verified compact `<= 20K` chars tools off, **`cascade-32`** 31-arm unverified `<= 20K` chars, **`cascade-28-32k`** 27-arm `<= 56K` chars or tools on using `run_python` across all 3 Qwen4 nodes, or **`cascade-8`** 7-arm 256K `> 56K` chars, with slow-slot 4090 handoff and wave-tail cutoff; explicit `offload-batch-16k` / `offload-batch-32k` / `3080-micro` / `3080-swarm` / `mbp-1m` also supported) with `--max-iters 2` or `3`, `--wave-size 62` (31-arm) or `54` (27-arm), and `--checkpoint`. Merge passing recipes via a single-writer merger into `rebuild/fragments.json` and `work/reviewed_regions.tsv`, and batch-retry `.local/hard_queue.jsonl` in ONE pass on **`nano-solo`** (Mistral 5 Nano 95B 1M `xhigh`/`max`, auto-escalating to `gvs5h-nano-swarm32k` on verify fail) or **`gvs5h-nano-swarm32k`** for weak-verify/spec-heavy failures.
- Once open rebuild gaps hit 0, run full `--assemble --compare-stock` on every module and verify the repacked encrypted update package passes `cmp` against stock.

For single-task zero-swap 35B escalation, use `gvs5h-qwen4-256k-board` (all-35B `>=256K` board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m) or `swarm-board-32k` (3-peer warm-32K rescue for `cascade-28-32k` hard tails). For wave-2 mid-tier RE hard queues (3.1x fewer output tokens than Qwen4), use `cascade-glimmer-8` (`8x 512K` Muse Glimmer 1.5 @ 219 t/s agg), `cascade-glimmer-22` (`22x 64K` @ 292 t/s agg), `glimmer-solo`, or `gvs5h-glimmer-board`. For Hermes-safe daily runs on 4090 `home`, use `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, or `daily-board`. For frontier 95B Mistral 5 Nano (`mistral5-nano` 512K/auto-1M, 1-slot), choose `nano-solo` (verified, 76/76 Suite 4), `gvs5h-nano-swarm32k` (`<= 120K` chars weak-verify/spec-heavy, 80/80 Suite 6), `gvs5h-nano-board` (`> 120K` chars), or `gvs5h-nano-audit` (1-slot sequential white-box audit), or `gvs5h-offload-nano` / `nano-3080-solo` on the 64GB 3080 when the 4090 is offline. For an unattended overnight deep single-task escalation (never for bulk waves), use `gvs5h-overnight` (4090 `deepseek-v4.1-flash` 1M DSpark `spec: 3` @ 40.1/123 t/s lead/auditor + max-context M5 Pro 1M & 3080 256K helpers). See [the full preset guide](../local-gvs5h/SKILL.md) for all 32 presets and slot limits.

### Phase 4: Behavioral inventory mapping via `local-gpu-batch`
- Run the deterministic gap auditor (`audit_*_deterministic_gaps.py`) first to clear `<256 B` fills, alignment pads, and proven PC-relative literal pools in seconds.
- Build a shared emulator harness (`scripts/*_replay_harness.py`, for example `ClusterReplay`) that auto-maps RAM/MMIO/scatter-copied pages, enables VFP/NEON (`CPACR` + `FPEXC.EN`) for graphics/codec routines, separates external `BL` calls (`stubs=`) from external `B` tail-jumps (`stop_at=`), uses native ARM `bx lr` stubs for Thumb-to-ARM `blx` veneers so Unicorn returns cleanly back to Thumb mode, accepts both ROM and copied-RAM VAs in `check_capstone_ranges`, and runs 4-fixture live stock Unicorn `probe_entries()` during packing.
- Pack remaining unclassified code windows by covering source file into **<= 900 to 1,100 B / <= 6 gap** clusters (folding nearby `<32 B` same-file slivers), excluding pure data-table rebuild scripts (`NON_THUMB_DATA_SOURCES`), in-flight manifests, and `.local/hard_queue.jsonl`.
- Embed the observed live probe traces and exact `trace_window=(win_lo, win_hi)` (RAM-mapped for copied code) directly in each prompt so workers bind assertions strictly to real observed traces instead of guessing fixtures.
- Validate with a dedicated `--check-cluster` subcommand using interval-union coverage so overlapping spans cannot inflate coverage.
- Run an autonomous daemonized multi-wave driver (`run_gvs5h_inv_waves.py`, `--max-iters 2` or `3`, `--wave-size 62` on 31-arm / `54` on 27-arm, 10 to 15 min `schedule` check-ins, single-writer merge, failed temp-file cleanup, exact-path commits) so the frontier agent reads only 1 summary line per wave.

### Phase 5: Hard-queue triage, final zero-LLM tail sweeps, and open-storage audit
- Inspect only the 200-char failure tails in `.local/hard_queue.jsonl`:
  - Fix shared harness/packer bugs, archive/clear `.local/hard_queue.jsonl`, and re-pack fresh on `auto` (`cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`, 0 swaps).
  - Batch genuine hard tasks into ONE **`nano-solo`** (Mistral 5 Nano 95B `mistral5-nano` **1M/slot**, auto-escalates to `gvs5h-nano-swarm32k` on verify fail) or **`gvs5h-nano-swarm32k`** / **`gvs5h-nano-board`** / **`gvs5h-nano-audit`** pass (or a single on-demand cloud escalation shard per `hybrid-gpu-cloud-batch`). For single large-context whole-subsystem reviews (`> 32K` total tokens/slot), route directly to `qwen4-35b-a3b` (1M/slot), `gvs5h-qwen4-256k-board` (all-35B `>=256K` board, 0 swap), or `mbp-1m` (1x M5 Pro 1M standalone).
- After code waves finish, run one final deterministic Unicorn sweep over any remaining ARM/Thumb veneers, `tbb`/`tbh` tables, leading odd-address zero pads (exposing aligned Thumb bodies), and standalone 2-byte Thumb control-flow tails (`bx lr`, `b #target`, `pop {..., pc}`, `nop`) strictly inside code regions.
- **Tiered `.rodata` and residual sweeps:** After 2 to 4 KB probe data shards validate a table pattern, escalate to 110 to 534 KB macro-family shards and `_gaps.tsv`-backed full address-band residual sweeps instead of inlining thousands of gaps into JSONL (this closed ~3.8 MB on K-1 in ~35 min at 100% pass rate).
- **Whole-image open-consumer resolution pass:** Close remaining open-consumer `.rodata` spans with a whole-image ROM+RAM 32-bit pointer, `movw`/`movt`, `adr`, and base+offset consumer scan that separates Unicorn-verified indirect consumers from provably dead or linker-orphaned bytes. Never accept a blanket boot-shadow `memcpy` as semantic consumer proof: register only genuinely consumer-verified spans and document remaining open-consumer storage honestly.
- **Single-worker deterministic pipeline builders for deep passes:** For post-0-gap symbol reconstruction (`a-symbols.csv` / `b-symbols.csv`) and embedded coprocessor disassembly (for example ARM9 Wi-Fi or FR80/FR81S codec images), spend one worker call building reusable deterministic scripts instead of fanning out per-function shards.
- Re-run `scripts/inventory_coverage.py`, `scripts/rebuild_firmware.py --assemble --compare-stock`, and the encrypted package repack + `cmp` check, then update `work/inventory.md`, `work/firmware_rebuild.md`, `work/address_index.md`, and `work/<device>_firmware_map.md`.
