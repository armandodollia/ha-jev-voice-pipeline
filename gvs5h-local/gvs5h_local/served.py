"""For a gateway that found its own models (gvs5h-router).

The rest of this package knows the machines, models and presets of one home cluster. Such a gateway has others, so what
it serves is all there is: no machine, model or preset from here is assumed, and no other address is asked.
"""

from __future__ import annotations

import copy
from typing import Any

from .routing_core import ModelCatalog

HOME_NODES = ("rtx4090", "rtx3080", "m5_pro", "ps5")
AUTO_NAMES = ("auto", "daily")


class NoModelsYet(ValueError):
    """The gateway answers, but none of its machines has a model right now."""

    def __init__(self) -> None:
        super().__init__("The gateway has no models right now. Start one on any of its machines, then try again.")


def discovered(cfg: dict[str, Any]) -> bool:
    """Whether the presets come from a gateway that found its models by itself."""
    return cfg.get("generated_by") == "gvs5h-router"


def auto_preset(cfg: dict[str, Any], kind: str) -> str | None:
    """The preset the gateway picked for `kind` ("task" or "batch"), or None when it doesn't pick."""
    presets = cfg.get("presets") or {}
    if discovered(cfg) and not presets:
        raise NoModelsYet()
    name = (cfg.get("auto_presets") or {}).get(kind)
    return name if name in presets else None


def lead_model(cfg: dict[str, Any]) -> str:
    return cfg["presets"][auto_preset(cfg, "task")]["model"] if cfg.get("presets") else ""


class ServedCatalog(ModelCatalog):
    """The gateway's catalog. Whoever asks for the model of a machine or tier it doesn't have gets the lead model."""

    def __init__(self, data: dict[str, Any], lead: str) -> None:
        super().__init__(data)
        self._lead = lead

    def clone(self) -> ServedCatalog:
        return ServedCatalog(self.to_dict(), self._lead)

    def default_model_for_node(self, node: str) -> str:
        return super().default_model_for_node(node) if node in self.nodes else self._lead

    def model_for_4090_tier(self, tier_name: str | None) -> str:
        return self._lead


def _node(name: str) -> str:
    """Everywhere else in this package the names of the home cluster mean its machines, so a found one gets another."""
    return f"{name}@gateway" if name in HOME_NODES else name


def _nodes(cfg: dict[str, Any]) -> dict[str, Any]:
    return {_node(name): node for name, node in ((cfg.get("catalog") or {}).get("nodes") or {}).items()}


def catalog(cfg: dict[str, Any]) -> ServedCatalog:
    data = cfg.get("catalog") or {}
    models = {mid: {**model, "node": _node(str(model.get("node") or ""))} for mid, model in (data.get("models") or {}).items()}
    return ServedCatalog({**data, "nodes": _nodes(cfg), "models": models}, lead_model(cfg))


def cluster(cfg: dict[str, Any]) -> dict[str, Any]:
    """Which machines can be used. The home cluster's are listed as absent, because the solver asks for them by name."""
    return {
        **{name: {"available": False, "state": "unavailable"} for name in HOME_NODES},
        **{name: {"available": node.get("online") is not False, "served": True} for name, node in _nodes(cfg).items()},
    }


def nothing_available(nodes: dict[str, Any] | None) -> bool:
    """Whether every machine is known to be away: the home cluster's, and the ones a gateway found."""
    if not isinstance(nodes, dict):
        return False
    return all(n in nodes and not (nodes[n] or {}).get("available", True) for n in ("rtx4090", "rtx3080", "m5_pro")) \
        and not any(isinstance(n, dict) and n.get("served") and n["available"] for n in nodes.values())


def chat_models(cfg: dict[str, Any]) -> list[str]:
    """Every chat model, the ones of the batch preset first, then by context size."""
    pool = cfg["presets"][auto_preset(cfg, "batch")]["pool_models"]
    models = catalog(cfg).all_models()
    others = sorted((m for m in models if "chat" in models[m]["roles"]), key=lambda m: -int(models[m]["ctx"]))
    return list(dict.fromkeys([*pool, *others]))


def route(
    cfg: dict[str, Any],
    mode: str,
    classification: dict[str, Any],
    *,
    needs_vision: bool = False,
    needs_video: bool = False,
) -> dict[str, Any]:
    """The route for auto, daily or one preset, in the form of router.resolve_session_route. A chat can outlive its preset,
    and then gets what the gateway picks."""
    lead, models = lead_model(cfg), catalog(cfg)
    if mode in AUTO_NAMES or mode not in cfg["presets"]:
        solve_preset, batch_preset = auto_preset(cfg, "task"), auto_preset(cfg, "batch")
    else:
        solve_preset = batch_preset = mode
        lead = cfg["presets"][mode].get("model") or lead
    needed = {kind for kind, wanted in (("image", needs_vision), ("video", needs_video)) if wanted}
    able = [m for m in (lead, *chat_models(cfg)) if needed <= set(models.modalities_of(m))]
    model = able[0] if able else lead
    return {
        "mode": mode,
        "orchestrator_model": model,
        "solve_preset": solve_preset,
        "batch_preset": batch_preset,
        "work_type": classification.get("work_type"),
        "tooling_domain": classification.get("tooling_domain") or "none",
        "tool_mode": classification.get("tool_mode") or "python",
        "direct_solve": False,
        "unavailable": not able,
        "excluded": [],
        "cluster": cluster(cfg),
        "summary": f"[{mode}] {model}, solve with {solve_preset}, batches with {batch_preset}",
    }


_PRESET_HELP = "Optional preset (see cluster_status). Leave it out to use the one the gateway picks."
TOOL_HELP = {
    "run_command": (
        "Run a short shell command in the workspace directory (e.g., pytest, git status, git diff, running an existing "
        "script, a quick look at a file). Do not write or debug large scripts with it, and do not edit code files. "
        "Use gvs5h_solve or gvs5h_batch for those."
    ),
    "cluster_status": "Show the machines the gateway found, their models, and the GVS5H presets.",
    "swarm_explore": (
        "Launch 2 to 4 parallel research sub-agents on the gateway's models. Each can list, search and read files and run "
        "shell inspection commands for several rounds, and returns verified findings. Use it when you have 2 or more "
        "files, binary regions or hypotheses to look into at once."
    ),
    "gvs5h_solve": (
        "Dispatch a focused code edit, bug fix or implementation to the fresh-context solver, which retries until "
        "verify_cmd passes. Leave preset out unless the user names one."
    ),
    "gvs5h_batch": (
        "Run many independent tasks at once on every slot of the gateway's models. output_files must not overlap "
        "between tasks. Leave preset out unless the user names one."
    ),
}


def tool_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chat bridge's tools without those for the home cluster's PS5, described without its machines."""
    out = []
    for spec in specs:
        if spec["function"]["name"] in ("ps5lm_watch", "triage_task"):
            continue
        spec = copy.deepcopy(spec)
        function = spec["function"]
        function["description"] = TOOL_HELP.get(function["name"], function["description"])
        properties = function["parameters"]["properties"]
        if "preset" in properties:
            properties["preset"]["description"] = _PRESET_HELP
        if function["name"] == "swarm_explore":
            properties["tasks"]["description"] = "Up to 6 independent research tasks."
        out.append(spec)
    return out
