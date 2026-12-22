"""MCP stdio server exposing the local multi-machine GVS5H solver to T3 Code, Claude, Codex, OpenCode, and Hermes."""

from __future__ import annotations

import json
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from .gateway import check_gateway_health, check_mac_resources
from .presets import list_presets, load_config, presets_path
from .solver import solve_batch, solve_task

mcp = MCPServer(
    name="gvs5h-local",
    instructions=(
        "Local multi-machine GVS5H fresh-context solver backed by RTX 4090 (Basalt), "
        "Apple M5 Pro (Splash), PS5 (jev-decision), and RTX 3080 (Strata). "
        "Use gvs5h_presets to check live health and presets, gvs5h_solve for one verified task, "
        "and gvs5h_batch to drain multiple independent tasks in parallel across up to 31 GPU arms "
        "without swapping the 4090 model mid-batch."
    ),
)


@mcp.tool(
    name="gvs5h_presets",
    description=(
        "List available local GVS5H modes (auto, daily, gvs5h-overnight) and active presets (nano-solo, gvs5h-nano-swarm32k, "
        "gvs5h-nano-board, gvs5h-nano-audit, gvs5h-overnight, glimmer-solo, gvs5h-glimmer-board, cascade-glimmer-8, "
        "cascade-glimmer-22, home-race, apex-multi, gvs5h-qwen4-256k-board, swarm-board-32k, cascade-fast-22, "
        "cascade-32, cascade-28-32k, cascade-8, daily, daily-race, gvs5h-daily, gvs5h-daily-256k, daily-board, "
        "gvs5h-offload, gvs5h-offload-nano, nano-3080-solo, offload-batch-16k, offload-batch-32k, 3080-micro, "
        "3080-swarm, 3080-only, micro-board-16k, mbp-1m) along with live home gateway health and Mac M5 Pro memory status."
    ),
)
def tool_gvs5h_presets(check_health: bool = True) -> dict[str, Any]:
    cfg = load_config()
    presets = list_presets()
    summary = {
        name: {
            "desc": p.get("desc"),
            "engine": p.get("engine"),
            "slot_4090": p.get("slot_4090"),
            "max_parallel": p.get("max_parallel"),
            "uses_m5": bool(p.get("uses_m5")),
        }
        for name, p in presets.items()
    }
    out: dict[str, Any] = {
        "default_preset": cfg.get("default_preset", "auto"),
        "presets_file": str(presets_path()),
        "presets": summary,
    }
    if check_health:
        out["gateway"] = check_gateway_health()
        ok, mac = check_mac_resources()
        out["mac_m5"] = {"ok": ok, **mac}
    return out


@mcp.tool(
    name="gvs5h_solve",
    description=(
        "Solve one self-contained coding, assembly, or verification task using the local GVS5H "
        "fresh-context loop across your 4090 + M5 Pro + 3080 GPUs. Provide output_files and "
        "verify_cmd whenever possible so the loop retries with real compiler/test feedback until "
        "exit code 0. Primary modes: auto (default: PS5 smart cluster + auto-offload), daily (Hermes-safe zero-swap), "
        "gvs5h-overnight (DeepSeek V4.1 Flash 1M). "
        "All explicit preset IDs work — Mistral 5 Nano 95B runs at 512K fast / auto-1M ctx and is the strongest model at all context lengths "
        "(gvs5h-nano-board for strongest long-context 1M board, nano-solo for solo, gvs5h-nano-swarm32k for <=120K 5-peer swarm, "
        "gvs5h-nano-audit for white-box audit); Muse Glimmer 1.5 30B (glimmer-solo, gvs5h-glimmer-board, cascade-glimmer-8, cascade-glimmer-22) "
        "is the fast mid-tier dense solver; 3080 64GB frontier offload uses gvs5h-offload-nano / nano-3080-solo; "
        "35B zero-swap options: gvs5h-qwen4-256k-board, gvs5h-daily, etc."
    ),
)
def tool_gvs5h_solve(
    task: str,
    workdir: str,
    preset: str = "auto",
    output_files: list[str] | None = None,
    context_files: list[str] | None = None,
    verify_cmd: str | None = None,
    max_iters: int = 5,
    timeout_s: int = 120,
    apply_on_pass_only: bool = True,
    task_id: str | None = None,
) -> dict[str, Any]:
    return solve_task(
        task=task,
        workdir=workdir,
        preset=preset,
        output_files=output_files,
        context_files=context_files,
        verify_cmd=verify_cmd,
        max_iters=max_iters,
        timeout_s=timeout_s,
        apply_on_pass_only=apply_on_pass_only,
        task_id=task_id,
    )


@mcp.tool(
    name="gvs5h_batch",
    description=(
        "Run a batch of independent tasks in parallel across the preset's GPU slot pool (preset='auto' picks "
        "31-arm cascade-fast-22 / cascade-32, 27-arm cascade-28-32k, or 7-arm cascade-8 with auto-offload; "
        "preset='daily' caps at 1 of 2 4090 home slots + 1x M5 Pro + 2x 3080 64K with zero 4090 swap). Each item in tasks needs: id, task, "
        "and optional workdir, output_files (must be non-overlapping across parallel items), "
        "context_files, verify_cmd, max_iters. Pass checkpoint_file (JSONL path) for resume."
    ),
)
def tool_gvs5h_batch(
    tasks: list[dict[str, Any]],
    preset: str = "auto",
    default_workdir: str | None = None,
    max_parallel: int | None = None,
    max_iters: int = 5,
    timeout_s: int = 120,
    apply_on_pass_only: bool = True,
    checkpoint_file: str | None = None,
) -> dict[str, Any]:
    res = solve_batch(
        tasks=tasks,
        preset=preset,
        default_workdir=default_workdir,
        max_parallel=max_parallel,
        max_iters=max_iters,
        timeout_s=timeout_s,
        apply_on_pass_only=apply_on_pass_only,
        checkpoint_file=checkpoint_file,
    )
    # Keep MCP response compact for the calling frontier agent; full detail lives in each artifact_dir/result.json
    compact_items = []
    for r in res["results"]:
        compact_items.append({
            "task_id": r.get("task_id"),
            "passed": r.get("passed"),
            "primary_model": r.get("primary_model"),
            "gate_tier": r.get("gate_tier"),
            "elapsed_s": r.get("elapsed_s"),
            "calls": r.get("calls"),
            "files_written": r.get("files_written"),
            "verify_rc": (r.get("verify") or {}).get("returncode"),
            "verify_tail": ((r.get("verify") or {}).get("output") or "")[-400:],
            "artifact_dir": r.get("artifact_dir"),
        })
    res["results"] = compact_items
    return res


def main() -> None:
    try:
        mcp.run(transport="stdio")
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
