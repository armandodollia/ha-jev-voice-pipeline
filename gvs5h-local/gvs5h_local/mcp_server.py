"""MCP stdio server exposing the local multi-machine GVS5H solver to T3 Code, Claude, Codex, OpenCode, and Hermes."""

from __future__ import annotations

import json
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from . import served
from .gateway import check_gateway_health, check_mac_resources
from .presets import get_catalog, list_presets, load_config, presets_path
from .router import explain_route
from .routing_core import ACCEPTED_SOLVE_EFFORTS
from .solver import solve_batch, solve_task

EffortArg = Literal.__getitem__(ACCEPTED_SOLVE_EFFORTS)
_EFFORT_LIST = "|".join(ACCEPTED_SOLVE_EFFORTS)


def _dynamic_presets_description() -> str:
    try:
        names = ", ".join(sorted(list_presets().keys()))
        if served.discovered(load_config()):
            return f"List the presets ({names}) and models of the gateway, and check that it answers."
        models = ", ".join(sorted(m for m, r in get_catalog().all_models().items() if r.get("kind") != "auto"))
        return (
            "List available local GVS5H modes (auto, daily, gvs5h-overnight, gvs5h-relay) and active presets "
            f"({names}) across catalog models ({models}) along with live gateway health and M5 Pro status."
        )
    except Exception:
        return "List available local GVS5H presets along with live gateway health and M5 Pro status."


def _description(tool: str, home: str) -> str:
    try:
        return served.TOOL_HELP[tool] if served.discovered(load_config()) else home
    except Exception:
        return home


def _instructions() -> str:
    try:
        if served.discovered(load_config()):
            return (
                "Local GVS5H fresh-context solver on the models of the user's own machines. Use gvs5h_presets to see "
                "the presets and models, gvs5h_solve for one verified task, and gvs5h_batch for many independent ones."
            )
    except Exception:
        pass
    return (
        "Local multi-machine GVS5H fresh-context solver backed by your self-adapting capability catalog "
        "(RTX 4090 Basalt, Apple M5 Pro Splash, PS5 jev-decision, RTX 3080 Strata). "
        "Use gvs5h_presets to inspect live health, models, and presets; gvs5h_solve for one verified task; "
        "and gvs5h_batch to drain independent tasks in parallel without mid-batch 4090 swaps."
    )


mcp = MCPServer(name="gvs5h-local", instructions=_instructions())


@mcp.tool(
    name="gvs5h_presets",
    description=_dynamic_presets_description(),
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
        if not served.discovered(cfg):
            ok, mac = check_mac_resources()
            out["mac_m5"] = {"ok": ok, **mac}
    return out


@mcp.tool(
    name="gvs5h_solve",
    description=_description(
        "gvs5h_solve",
        "Solve one self-contained coding, assembly, or verification task using the local GVS5H "
        "fresh-context loop across live cluster GPUs. Provide output_files and verify_cmd whenever possible "
        "so the loop retries with real compiler/test feedback until exit code 0. Primary modes: auto "
        "(self-adapting cluster router), daily (Hermes-safe zero heavy swap), gvs5h-overnight (lead-fleet "
        "overnight mode), gvs5h-relay (DeepSeek plans and reviews, Glimmer writes), or any explicit preset returned by gvs5h_presets. "
        f"Optional reasoning_effort overrides the preset default ({_EFFORT_LIST})."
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
    reasoning_effort: EffortArg | None = None,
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
        reasoning_effort=reasoning_effort,
    )


@mcp.tool(
    name="gvs5h_batch",
    description=_description(
        "gvs5h_batch",
        "Run a batch of independent tasks in parallel across the preset's GPU slot pool (preset='auto' "
        "picks the optimal catalog-sized pool with auto-offload and optional wave escalation; preset='daily' "
        "uses the Hermes-safe zero-swap pool). Each item needs: id, task, and optional workdir, non-overlapping "
        "output_files, context_files, verify_cmd, max_iters, reasoning_effort. Pass checkpoint_file (JSONL path) for fingerprinted resume, "
        f"and optional batch reasoning_effort ({_EFFORT_LIST}) for items without a per-item override."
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
    reasoning_effort: EffortArg | None = None,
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
        reasoning_effort=reasoning_effort,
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
