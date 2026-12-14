# Phase 0 to 2: REA/Ghidra Bootstrap and Whole-Image Ledgers

Reference guide for setting up a new REA firmware mapping repository cleanly before starting local GPU batches.

## 1. Repository layout and read-only stock contract

Keep stock binaries outside git (sibling private checkout or ignored path) and verify SHA-256 on every tool run via `work/modules.json`:

```json
{
  "A": {
    "file": "module_a.bin",
    "sha256": "<64-hex>",
    "size": "0xC0000",
    "base": "0x0",
    "data_order": "big"
  },
  "B": {
    "file": "module_b.bin",
    "sha256": "<64-hex>",
    "size": "0x1645460",
    "base": "0x90020000",
    "data_order": "little"
  }
}
```

Recommended directory split:
- `work/`: shared ledgers (`modules.json`, `inventory.md`, `reviewed_regions.tsv`, `address_index.md`, `firmware_rebuild.md`, `<device>_firmware_map.md`, `rea_workflow.md`) plus per-subsystem `module_<m>_*.md` notes.
- `rebuild/`: `fragments.json` plus `module_<m>/*.S`, `*.csv`, `*.inc` (and co-processor subdirs like `xtensa/`).
- `scripts/`: static exporters (`export_map.py`), `inventory_coverage.py`, `rebuild_firmware.py`, packers, mergers, wave drivers, and per-task verifiers (`verify_<m>_*.py`).
- `exports/`: compact machine-readable tables (`*.tsv`, `*.csv`, `rea-*.json`).
- `local/projects/` (gitignored, **no leading dot**): Ghidra `.gpr` projects.
- `.local/` (gitignored): analysis ELFs, inventory listings, GVS5H batch manifests, context files, checkpoints, and rebuilt binary test outputs.

## 2. REA and Ghidra setup quirks (macOS arm64)

1. **No dot-prefixed paths for Ghidra projects:** Ghidra 12.2 rejects project paths containing any segment starting with `.`. Put projects in `local/projects/`, never `.local/projects/`.
2. **macOS arm64 decompiler binary:** Official Ghidra 12.2 archives may lack `Ghidra/Features/Decompiler/os/mac_arm_64/decompile`. Build it once inside `Ghidra/Features/Decompiler/src/decompile/cpp`:
   ```sh
   make -j 6 ghidra_opt ARCH_TYPE="-arch arm64" OSDIR=mac_arm_64
   ```
   and install the built binary to `Ghidra/Features/Decompiler/os/mac_arm_64/decompile`.
3. **Health check and timeouts:**
   - Run `rea doctor --provider ghidra --json` with absolute `GHIDRA_INSTALL_DIR` and `JAVA_HOME` (JDK 25+ for Ghidra 12.2, Node matching REA's engine range).
   - Set `export REA_GHIDRA_STARTUP_TIMEOUT_MS=600000` for large images (>10 MB).
4. **Raw binary limits -> build analysis ELFs early:**
   - Raw binary REA queries do not materialize scatter-copied RAM ranges and can misread big-endian vectors on mixed-endian targets (such as BE-8 Cortex-M).
   - Trace the boot vector and scatter-copy table first with static Capstone (`scripts/export_map.py`), then generate local analysis ELFs (`.local/<mod>-analysis.elf`) that map ROM + scatter-copied RAM segments with the right entry point and ISA flags.
   - Import the analysis ELF with `analyzeHeadless`, then query that project via `REA_GHIDRA_PROJECT_PATH="$PWD/local/projects/<name>.gpr" rea function ...` (note: REA rejects project reuse with raw binary profiles, so always pair project reuse with the analysis ELF).
   - Filter bulky REA bundles with a small `jq` script (`scripts/rea_function.jq`) so only function bounds, direct references, and pseudocode enter `exports/rea-*.json`.

## 3. Whole-image byte accounting (`inventory_coverage.py`)

Treat every physical byte of every decoded module as accounted for exactly once across six classes:
- `function_instruction`
- `instruction_without_function`
- `defined_data`
- `uniform_fill` (automatic runs of >= 256 identical `0x00` or `0xFF` bytes)
- `code_data_conflict` (preserve and resolve explicitly in docs)
- `unclassified` (everything else)

Workflow:
1. Export Ghidra's baseline listing (`functions.tsv` and `listing.tsv`) once per module into `.local/inventory/<MOD>/`.
2. Track reviewed proof in `work/reviewed_regions.tsv` (`module\tstart_va\tend_va\tevidence\tclass`).
3. Recompute remaining maximal baseline gaps deterministically via `scripts/inventory_coverage.py <MOD> .local/inventory/<MOD>`, which outputs exact totals and writes `.local/inventory/<MOD>/unclassified-gaps.tsv` (`rom_start`, `rom_end`, `byte_count`, ...).
4. Remember: baseline `unclassified-gaps.tsv` measures bytes Ghidra missed that lack a `reviewed_regions.tsv` entry. Track rebuild coverage (`scripts/rebuild_firmware.py --list-gaps`) separately from semantic inventory coverage (`unclassified-gaps.tsv`).

## 4. Phase 2 deterministic pass (before and after GPU waves)

Close every mechanically provable category with zero LLM usage first, and re-run after code waves expose new boundary gaps (always merging new rows into cumulative export TSVs rather than overwriting earlier verified rows):
- **Uniform fills (`>= 256 B` and `< 256 B`):** Register `0x00` and `0xFF` spans in the uniform-fill manifest (`firmware_uniform_fill.md`) and verify every byte matches `fill_byte`.
- **Structured resource packs:** Write deterministic unpack/repack scripts for UTF-16/ASCII string tables, UI PNG/JPEG payloads, font/glyph bitmaps, and fixed lookup tables.
- **Assembly alignment pads (`<= 16 B`) and odd-start leading zero pads:** Verify pure `0x00` or ISA NOP (`0x00 0xBF` / `0xC0 0x46` Thumb NOP) pads strictly inside tracked `.S` code sections. Also detect 1 to 3 byte leading `0x00` pads at odd addresses right after NUL-terminated ASCII strings or odd-length `tbb` tables in code regions: closing the leading pad exposes the aligned Thumb code body behind it for even-aligned clustering.
- **PC-relative literal pools:** Verify 4-byte-aligned spans inside `.S` sections where every 32-bit word is proven loaded by a preceding PC-relative `ldr`/`vldr` (checking both direct ROM VA and copied RAM alias VA).
- **ARM/Thumb interworking veneers and `tbb`/`tbh` switch tables:** Mechanically Unicorn-execute 8-byte veneers (`bx pc; nop; ldr pc, [pc, #-4]`) and 4-byte ARM `ldr pc, [pc, #-4]` stubs to `until = target_word & ~1` confirming transfer to the following 32-bit target word. Decode preceding `tbb`/`tbh` instructions and verify every table entry resolves to a valid Thumb instruction boundary.
- **Standalone 2-byte Thumb control-flow tails (`bx lr`, `b #target`, `pop {..., pc}`, `nop`)** strictly inside code regions: batch-execute 1 instruction each in a single Unicorn instance (<1s for 500+ spans) instead of spending hundreds of LLM calls.
- **Never auto-mark open-consumer data:** If a data bank's semantic reader is unknown, rebuild its bytes accurately if verified structurally, but keep its semantic consumer explicitly marked open. A blanket boot-shadow `memcpy` (such as copying the first 4 MB of ROM to shadow RAM) proves bulk storage copy, not semantic field consumption.
