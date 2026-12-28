"""Shared pure-Python capability catalog, token/media estimator, and unified cluster router.

Zero external dependencies (stdlib only) so both `ha-jev-voice-pipeline/scripts/gateway.py`
and `gvs5h-local` (`router.py`, `gateway.py`, `solver.py`, `acp_bridge.py`, `mcp_server.py`)
consume the exact same model facts, availability parser, modality/context admission,
explicit-request parser, utility scorer, escalation ladder, and topology planner.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CATALOG_SCHEMA_VERSION = 2
IMAGE_TOKENS_EST = 1500
VIDEO_TOKENS_EST = 8000
CONTEXT_SAFETY_MARGIN = 1024
MIN_OUTPUT_ALLOWANCE = 1024
SWAP_CONFIDENCE_THRESHOLD = 0.80

_DEFAULT_CATALOG_PATHS = (
    Path(__file__).resolve().parent / "data" / "cluster_catalog.json",
    Path(__file__).resolve().parent.parent / "control-plane" / "cluster_catalog.json",
    Path(__file__).resolve().parent / "cluster_catalog.json",
)

# Negation and instruction-anchored directive guards so mentioning/negating a model never triggers a swap.
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:don'?t|do\s+not|doesn'?t|does\s+not|didn'?t|did\s+not|isn'?t|is\s+not|aren'?t|are\s+not|"
    r"wasn'?t|was\s+not|weren'?t|were\s+not|haven'?t|have\s+not|hasn'?t|has\s+not|hadn'?t|had\s+not|"
    r"can'?t|cannot|won'?t|will\s+not|shouldn'?t|should\s+not|wouldn'?t|would\s+not|"
    r"never|avoid|skip|without|instead\s+of|rather\s+than|not|no\s+longer|no|stop\s+using)\b",
    re.IGNORECASE,
)
_ASSISTANT_LEAD = (
    r"^\s*(?:(?:please|pls|ok|okay|hey|just|now|actually|also|then|and|let'?s|"
    r"go\s+ahead\s+and|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to|i'?d\s+like\s+(?:you\s+)?to)\s+)*"
)
_NON_MODEL_API_SUFFIX_RE = re.compile(
    r"^\s+(?:api|sdk|client|endpoint|webhook|library|package|module|key|token|service|integration|provider|embeddings?)\b",
    re.IGNORECASE,
)
_DIRECTIVE_PREFIX_RE = re.compile(
    _ASSISTANT_LEAD
    + r"(?:use|run(?:\s+this|\s+it)?\s+(?:on|with)|run\s+on|switch\s+to|route(?:\s+this|\s+it)?\s+to|pick|force|try|model\s*:|override\s*:)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_STRICT_DIRECTIVE_PREFIX_RE = re.compile(
    _ASSISTANT_LEAD
    + r"(?:use|run(?:\s+this|\s+it)?\s+on|run\s+on|switch\s+to|route(?:\s+this|\s+it)?\s+to|force|model\s*:|override\s*:)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;,]+|\b(?:but|however|although|though)\b", re.IGNORECASE)
_NON_MODEL_PRESET_TOKENS = re.compile(r"\bapex[- ]multi\b", re.IGNORECASE)


def load_catalog_dict(path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative cluster_catalog.json dict from explicit path, env, or package data."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    env_p = os.environ.get("GVS5H_CATALOG_FILE", "").strip()
    if env_p:
        candidates.append(Path(os.path.expanduser(env_p)))
    candidates.extend(_DEFAULT_CATALOG_PATHS)
    for p in candidates:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("models"), dict):
                    return data
        except Exception:
            continue
    return {"catalog_version": CATALOG_SCHEMA_VERSION, "nodes": {}, "tier_ranks": {}, "models": {}}


class ModelCatalog:
    """Declarative capability registry with live engine overlay and zero-hardcode queries."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        raw = copy.deepcopy(data) if isinstance(data, dict) else load_catalog_dict()
        self.version: int = int(raw.get("catalog_version") or CATALOG_SCHEMA_VERSION)
        self.nodes: dict[str, dict[str, Any]] = dict(raw.get("nodes") or {})
        self.tier_ranks: dict[str, int] = {
            str(k): int(v) for k, v in (raw.get("tier_ranks") or {}).items()
        }
        self._models: dict[str, dict[str, Any]] = {}
        self._alias_to_canonical: dict[str, str] = {}
        self._backend_to_canonical: dict[tuple[str, str], str] = {}
        self._profile_to_canonical: dict[tuple[str, str], str] = {}

        for mid, entry in (raw.get("models") or {}).items():
            if isinstance(entry, dict):
                self._register_entry(str(mid), entry)

    def _register_entry(self, mid: str, entry: dict[str, Any]) -> None:
        rec = dict(entry)
        rec["id"] = mid
        rec.setdefault("modalities", ["text"])
        rec.setdefault("roles", [])
        rec.setdefault("slots", 1)
        rec.setdefault("ctx", 131072)
        rec.setdefault("hard_max_tokens", min(32768, int(rec["ctx"])))
        rec.setdefault("rank", 1)
        rec.setdefault("cold_load_s", 0.0)
        rec.setdefault("est_decode_tps", 80.0)
        rec.setdefault("est_prefill_tps", 1500.0)
        rec.setdefault("est_output_ratio", 1.0)
        rec.setdefault("supports_tools", True)
        rec.setdefault("supports_penalties", True)
        rec.setdefault("effort_map", {})
        rec.setdefault("refused_params", [])
        rec.setdefault("sampling_defaults", {})
        rec.setdefault("aliases", [])
        rec.setdefault("explicit_keywords", [])
        self._models[mid] = rec
        self._alias_to_canonical[mid.lower()] = mid
        for al in rec.get("aliases") or []:
            if isinstance(al, str) and al.strip():
                self._alias_to_canonical[al.strip().lower()] = mid
        node = str(rec.get("node") or "")
        bm = str(rec.get("backend_model") or "")
        prof = str(rec.get("profile") or "")
        # Prefer auto_selectable or higher-ctx canonical entries when mapping backend->canonical
        if node and bm:
            key = (node, bm.lower())
            prev = self._backend_to_canonical.get(key)
            if prev is None or (rec.get("auto_selectable") and not self._models[prev].get("auto_selectable")):
                self._backend_to_canonical[key] = mid
        if node and prof:
            key_p = (node, prof.lower())
            prev_p = self._profile_to_canonical.get(key_p)
            if prev_p is None or (rec.get("auto_selectable") and not self._models[prev_p].get("auto_selectable")):
                self._profile_to_canonical[key_p] = mid

    def clone(self) -> "ModelCatalog":
        return ModelCatalog(self.to_dict())

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelCatalog":
        """Load a ModelCatalog from a JSON file path."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(data if isinstance(data, dict) else {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "catalog_version": self.version,
            "nodes": copy.deepcopy(self.nodes),
            "tier_ranks": dict(self.tier_ranks),
            "models": copy.deepcopy(self._models),
        }

    _KNOWN_MODEL_PREFIXES: frozenset[str] = frozenset({"gvs5h", "home", "home-llm", "local", "openai", "gateway"})

    def resolve_id(self, model_id: str | None) -> str | None:
        if not model_id:
            return None
        s = str(model_id).strip()
        if not s:
            return None
        if s in self._models:
            return s
        al_direct = self._alias_to_canonical.get(s.lower())
        if al_direct:
            return al_direct
        if "/" in s:
            prefix, rest = s.split("/", 1)
            if prefix.strip().lower() not in self._KNOWN_MODEL_PREFIXES:
                return None
            s = rest.strip()
            if not s:
                return None
            if s in self._models:
                return s
            return self._alias_to_canonical.get(s.lower())
        return None

    def get(self, model_id: str | None) -> dict[str, Any] | None:
        cid = self.resolve_id(model_id)
        return self._models.get(cid) if cid else None

    def all_models(self) -> dict[str, dict[str, Any]]:
        return dict(self._models)

    def all_public_ids(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for mid, rec in self._models.items():
            if mid not in seen:
                out.append(mid)
                seen.add(mid)
            for al in rec.get("aliases") or []:
                if al and al not in seen:
                    out.append(al)
                    seen.add(al)
        return out

    def overlay_live_inventory(
        self,
        *,
        basalt_models: list[dict[str, Any]] | None = None,
        strata_3080_status: dict[str, Any] | None = None,
        splash_status: dict[str, Any] | None = None,
    ) -> "ModelCatalog":
        """Return a new catalog with live engine capabilities overlaid.

        Any unknown live Basalt model is registered as usable by explicit name,
        marked `unknown_live=True`, `auto_selectable=False`, and `preserve_warm=True`
        so Auto will never evict it.
        """
        cat = self.clone()

        if isinstance(basalt_models, list):
            for item in basalt_models:
                if not isinstance(item, dict):
                    continue
                raw_id = str(item.get("id") or "").strip()
                if not raw_id:
                    continue
                cid = cat.normalize_backend_model("rtx4090", raw_id, exact_only=True)
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
                bas = item.get("basalt") if isinstance(item.get("basalt"), dict) else {}
                reas = item.get("reasoning") if isinstance(item.get("reasoning"), dict) else {}
                n_ctx = int(meta.get("n_ctx") or item.get("context_length") or 0)
                slots = int(bas.get("slots") or 0)
                has_mod_info = bool(arch.get("input_modalities")) or ("video" in bas)
                mods = list(arch.get("input_modalities") or [])
                if bas.get("video") and "video" not in mods:
                    mods.append("video")
                if not mods:
                    mods = ["text"]
                efforts = list(reas.get("supported_efforts") or [])
                status_val = str((item.get("status") or {}).get("value") or "").lower()
                asleep = bool(item.get("asleep", False))

                if cid and cid in cat._models:
                    rec = cat._models[cid]
                    if n_ctx > 0:
                        rec["ctx"] = n_ctx
                    if slots > 0:
                        rec["slots"] = slots
                        if slots == 1 and rec.get("allow_auto_reuse") is True and rec.get("preserve_warm") is False:
                            rec["allow_auto_reuse"] = False
                            rec["preserve_warm"] = True
                    if has_mod_info:
                        if arch.get("input_modalities"):
                            merged_mods = list(arch.get("input_modalities") or [])
                            if "text" not in merged_mods:
                                merged_mods.insert(0, "text")
                        else:
                            # Slim entry with only bas.video: preserve existing modalities (text/image) and union/remove video
                            merged_mods = list(rec.get("modalities") or ["text"])
                            if "text" not in merged_mods:
                                merged_mods.insert(0, "text")
                        if bas.get("video") and "video" not in merged_mods:
                            merged_mods.append("video")
                        elif "video" in bas and not bas.get("video") and "video" in merged_mods:
                            merged_mods = [m for m in merged_mods if m != "video"]
                        rec["modalities"] = merged_mods
                    if efforts:
                        rec["supported_efforts"] = efforts
                    rec["live_status"] = status_val
                    rec["asleep"] = asleep
                else:
                    # Unknown model discovered live on Basalt: listable, usable, protected from eviction!
                    cat._register_entry(
                        raw_id,
                        {
                            "kind": "strata",
                            "node": "rtx4090",
                            "engine": "basalt",
                            "resource_group": "rtx4090_basalt",
                            "backend_model": raw_id,
                            "profile": raw_id,
                            "family": f"unknown:{raw_id}",
                            "tier": "unknown",
                            "tier_4090": raw_id,
                            "rank": 99,
                            "ctx": n_ctx or 131072,
                            "hard_max_tokens": min(65536, n_ctx or 131072),
                            "slots": slots or 1,
                            "modalities": mods,
                            "supported_efforts": efforts,
                            "auto_selectable": False,
                            "allow_auto_reuse": False,
                            "preserve_warm": True,
                            "overnight_only": False,
                            "unknown_live": True,
                            "live_status": status_val,
                            "asleep": asleep,
                            "roles": ["chat"],
                            "name": f"{raw_id} (discovered live on Basalt)",
                        },
                    )

        if isinstance(strata_3080_status, dict):
            vis = strata_3080_status.get("vision")
            vis_avail = bool(vis.get("available")) if isinstance(vis, dict) else None
            raw_mid = str(strata_3080_status.get("model") or strata_3080_status.get("model_id") or "").strip()
            prof = str(strata_3080_status.get("profile") or "").strip().lower()
            conc = strata_3080_status.get("concurrency") if isinstance(strata_3080_status.get("concurrency"), dict) else {}
            ctx_obj = strata_3080_status.get("context") if isinstance(strata_3080_status.get("context"), dict) else {}
            live_slots = int(conc.get("serving") or strata_3080_status.get("slots_total") or 0)
            live_ctx = int(ctx_obj.get("native") or strata_3080_status.get("cache_max_tokens") or strata_3080_status.get("n_ctx") or 0)
            cid3 = cat.normalize_backend_model("rtx3080", raw_mid, profile=prof, n_ctx=live_ctx, slots=live_slots)
            if cid3 and cid3 in cat._models and cat._models[cid3].get("node") == "rtx3080":
                rec = cat._models[cid3]
                if live_ctx > 0:
                    rec["ctx"] = live_ctx
                if live_slots > 0:
                    rec["slots"] = live_slots
                if vis_avail is not None:
                    mods = [m for m in rec.get("modalities", ["text"]) if m != "image"]
                    if vis_avail:
                        mods.append("image")
                    rec["modalities"] = mods

        if isinstance(splash_status, dict):
            vis_flag = splash_status.get("vision")
            in_mods = splash_status.get("input_modalities")
            max_ctx = int(
                splash_status.get("maximum_context_tokens")
                or splash_status.get("max_context")
                or (splash_status.get("capabilities") or {}).get("max_context_tokens")
                or 0
            )
            for mid, rec in cat._models.items():
                if rec.get("node") != "m5_pro":
                    continue
                if max_ctx > 0:
                    rec["ctx"] = max_ctx
                if isinstance(in_mods, list) and in_mods:
                    rec["modalities"] = [str(x).lower() for x in in_mods]
                elif isinstance(vis_flag, bool):
                    mods = [m for m in rec.get("modalities", ["text"]) if m != "image"]
                    if vis_flag:
                        mods.append("image")
                    rec["modalities"] = mods

        return cat

    with_live_overlay = overlay_live_inventory

    # --- Pure capability query helpers ---

    def node_of(self, model_id: str | None) -> str:
        rec = self.get(model_id)
        return str(rec.get("node") or "") if rec else ""

    def is_node_model(self, model_id: str | None, node: str) -> bool:
        return self.node_of(model_id) == node

    def family_of(self, model_id: str | None) -> str:
        rec = self.get(model_id)
        return str(rec.get("family") or "") if rec else ""

    def tier_of(self, model_id: str | None) -> str:
        rec = self.get(model_id)
        return str(rec.get("tier") or "") if rec else ""

    def tier_4090_of(self, model_id: str | None) -> str | None:
        rec = self.get(model_id)
        if not rec or rec.get("node") != "rtx4090":
            return None
        t = rec.get("tier_4090")
        return str(t) if t else None

    def model_for_4090_tier(self, tier_name: str | None) -> str:
        t = str(tier_name or "").strip().lower()
        # Prefer auto_selectable canonical model matching tier_4090
        best: str | None = None
        for mid, rec in self._models.items():
            if rec.get("node") == "rtx4090" and str(rec.get("tier_4090") or "").lower() == t:
                if rec.get("auto_selectable"):
                    return mid
                if best is None:
                    best = mid
        if best:
            return best
        return str((self.nodes.get("rtx4090") or {}).get("default_model") or "qwen4-35b-a3b")

    def rank_of(self, model_id: str | None) -> int:
        rec = self.get(model_id)
        return int(rec.get("rank") or 0) if rec else 0

    def tier_rank(self, tier_name: str | None) -> int:
        if not tier_name:
            return 0
        t = str(tier_name).strip().lower()
        if t in self.tier_ranks:
            return self.tier_ranks[t]
        for rec in self._models.values():
            if str(rec.get("tier_4090") or "").lower() == t or str(rec.get("tier") or "").lower() == t:
                return int(rec.get("rank") or 0)
        return 0

    def ctx_of(self, model_id: str | None, default: int = 131072) -> int:
        rec = self.get(model_id)
        return int(rec.get("ctx") or default) if rec else default

    def hard_max_tokens_of(self, model_id: str | None, default: int = 32768) -> int:
        rec = self.get(model_id)
        return int(rec.get("hard_max_tokens") or default) if rec else default

    def slots_of(self, model_id: str | None) -> int:
        rec = self.get(model_id)
        return max(1, int(rec.get("slots") or 1)) if rec else 1

    def profile_of(self, model_id: str | None) -> str:
        rec = self.get(model_id)
        return str(rec.get("profile") or "") if rec else ""

    def modalities_of(self, model_id: str | None) -> set[str]:
        rec = self.get(model_id)
        return set(rec.get("modalities") or ["text"]) if rec else {"text"}

    def supports_modalities(self, model_id: str | None, required: set[str] | list[str]) -> bool:
        return set(required).issubset(self.modalities_of(model_id))

    def roles_of(self, model_id: str | None) -> set[str]:
        rec = self.get(model_id)
        return set(rec.get("roles") or []) if rec else set()

    def is_preserve_warm(self, model_id: str | None) -> bool:
        rec = self.get(model_id)
        if not rec:
            return True  # Unknown models are protected from eviction!
        return bool(rec.get("preserve_warm", False)) or bool(rec.get("unknown_live", False))

    def is_overnight_only(self, model_id: str | None) -> bool:
        rec = self.get(model_id)
        return bool(rec.get("overnight_only", False)) if rec else False

    def is_live_solver(self, model_id: str | None) -> bool:
        rec = self.get(model_id)
        return bool(rec.get("live_solver", False)) if rec else False

    def supports_tools(self, model_id: str | None) -> bool:
        rec = self.get(model_id)
        return bool(rec.get("supports_tools", True)) if rec else True

    def batch_slot_tps_of(self, model_id: str | None, default: float = 40.0) -> float:
        rec = self.get(model_id)
        if not rec:
            return default
        if rec.get("est_batch_slot_tps") is not None:
            return max(1.0, float(rec["est_batch_slot_tps"]))
        return max(1.0, float(rec.get("est_decode_tps") or default))

    def supports_penalties(self, model_id: str | None) -> bool:
        rec = self.get(model_id)
        return bool(rec.get("supports_penalties", True)) if rec else True

    def refused_params_of(self, model_id: str | None) -> list[str]:
        rec = self.get(model_id)
        return list(rec.get("refused_params") or []) if rec else []

    def effort_map_of(self, model_id: str | None) -> dict[str, str]:
        rec = self.get(model_id)
        return dict(rec.get("effort_map") or {}) if rec else {}

    def sampling_defaults_of(self, model_id: str | None) -> dict[str, Any]:
        rec = self.get(model_id)
        return dict(rec.get("sampling_defaults") or {}) if rec else {}

    def default_model_for_node(self, node: str) -> str:
        d = (self.nodes.get(node) or {}).get("default_model")
        if d:
            return str(d)
        for mid, rec in self._models.items():
            if rec.get("node") == node and rec.get("auto_selectable"):
                return mid
        return ""

    def models_for_node(self, node: str) -> list[dict[str, Any]]:
        return [rec for rec in self._models.values() if rec.get("node") == node]

    def normalize_backend_model(
        self,
        node: str,
        raw_id: str | None,
        *,
        profile: str | None = None,
        n_ctx: int = 0,
        slots: int = 0,
        exact_only: bool = False,
    ) -> str | None:
        """Map a raw backend model/profile name on `node` to its canonical catalog model ID."""
        s = str(raw_id or "").strip()
        if (
            not exact_only
            and node == "rtx3080"
            and s
            and s.lower() not in ("none", "null", "unloaded", "idle")
            and not is_known_managed_3080_model_id(self, s)
        ):
            return s
        prof_norm = str(profile or "").strip().lower()
        if prof_norm:
            p_hit = self._profile_to_canonical.get((node, prof_norm))
            if p_hit:
                return p_hit
            # Unknown/legacy profile (e.g. legacy 3080 "64k") must NEVER silently alias onto a different catalog profile!
            if not exact_only and any(n == node for n, _ in self._profile_to_canonical):
                return None
        if s and s.lower() not in ("none", "null", "unloaded", "idle"):
            # When multiple profiles on `node` share the same backend_model (e.g. 3080 qwen4-3080 across 1m/256k/swarm/micro),
            # disambiguate by live (slots, n_ctx) before falling back to `_backend_to_canonical` so live overlays never clobber 1m!
            shared = [
                (mid, rec)
                for mid, rec in self._models.items()
                if rec.get("node") == node and str(rec.get("backend_model") or "").strip().lower() == s.lower()
            ]
            if len(shared) > 1 and (n_ctx > 0 or slots > 0):
                for mid, rec in shared:
                    if slots > 0 and n_ctx > 0 and rec.get("slots") == slots and rec.get("ctx") == n_ctx:
                        return mid
                if slots == 0 and n_ctx > 0:
                    for mid, rec in shared:
                        if rec.get("ctx") == n_ctx:
                            return mid
                return None
            b_hit = self._backend_to_canonical.get((node, s.lower()))
            if b_hit:
                return b_hit
            if exact_only:
                if s in self._models and self.node_of(s) == node:
                    return s
                al_hit = self._alias_to_canonical.get(s.lower())
                if al_hit and self.node_of(al_hit) == node:
                    return al_hit
                return s
            if node == "rtx3080" and not is_known_managed_3080_model_id(self, s):
                return s
            c_hit = self.resolve_id(s)
            if c_hit and self.node_of(c_hit) == node:
                return c_hit
            # Substring match against explicit keywords/backend names for display names (e.g., NemoChonk)
            low = s.lower()
            if re.search(r"-(?:64k|legacy\b)", low):
                return s
            for mid, rec in self._models.items():
                if rec.get("node") != node:
                    continue
                if n_ctx > 0 and rec.get("ctx") and int(rec["ctx"]) != n_ctx:
                    continue
                if slots > 0 and rec.get("slots") and int(rec["slots"]) != slots:
                    continue
                if rec.get("profile") and rec["profile"].lower() in low and rec["profile"].lower() != "home":
                    return mid
                if rec.get("family") and rec["family"].lower() in low and rec.get("auto_selectable"):
                    if not profile or rec.get("profile", "").lower() == profile.lower():
                        return mid
            return s  # Preserve unknown model ID!
        if n_ctx > 0 or slots > 0:
            for mid, rec in self._models.items():
                if rec.get("node") != node:
                    continue
                if slots > 0 and n_ctx > 0 and rec.get("slots") == slots and rec.get("ctx") == n_ctx:
                    return mid
            for mid, rec in self._models.items():
                if rec.get("node") != node:
                    continue
                if n_ctx > 0 and rec.get("ctx") == n_ctx:
                    return mid
        return None


# ---------------------------------------------------------------------------
# Intent-aware explicit model request detection (fixes negation & mention bugs)
# ---------------------------------------------------------------------------

def detect_explicit_model_request(
    text: str,
    catalog: ModelCatalog,
) -> tuple[str | None, str | None]:
    """Detect if `text` explicitly directs routing to a specific catalog model.

    Returns (canonical_model_id, matched_keyword) or (None, None).
    Negations ("don't use mistral 5"), meta-questions ("why was mistral 5 slow?"),
    and unrelated preset mentions ("apex-multi") are rejected.
    """
    if not text or not text.strip():
        return None, None
    # Normalize curly apostrophes/quotes (common on phones) before negation & directive checks!
    norm_text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    cleaned = _NON_MODEL_PRESET_TOKENS.sub(" ", norm_text)

    # Build candidate (keyword, model_id) pairs longest-first so specific aliases win.
    pairs: list[tuple[str, str]] = []
    for mid, rec in catalog.all_models().items():
        if rec.get("kind") == "auto" or rec.get("tier") == "decision":
            continue
        kws = list(rec.get("explicit_keywords") or []) + [mid]
        for kw in kws:
            kw_s = str(kw).strip()
            if len(kw_s) >= 3:
                pairs.append((kw_s, mid))
    pairs.sort(key=lambda x: len(x[0]), reverse=True)

    for kw, mid in pairs:
        pat = re.compile(
            r"(?<![A-Za-z0-9_-])(?<![A-Za-z0-9]\.)" + re.escape(kw) + r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
            re.IGNORECASE,
        )
        rec = catalog.get(mid) or {}
        is_overnight_only = bool(rec.get("overnight_only"))
        for m in pat.finditer(cleaned):
            # Extract the current clause preceding the mention so clause-wide negations are caught reliably
            clause_start = 0
            for sep in _CLAUSE_SPLIT_RE.finditer(cleaned[: m.start()]):
                clause_start = sep.end()
            clause_prefix = cleaned[clause_start : m.start()]
            # Reject if ANY negation word appears in this clause ("don't try deepseek", "No peer board", "We can't use deepseek anymore")
            if _CLAUSE_NEGATION_RE.search(clause_prefix):
                continue
            # Reject code/API integration mentions like "Use DeepSeek API for embeddings in our service"
            if _NON_MODEL_API_SUFFIX_RE.search(cleaned[m.end() :]):
                continue
            dir_re = _STRICT_DIRECTIVE_PREFIX_RE if is_overnight_only else _DIRECTIVE_PREFIX_RE
            has_directive = bool(dir_re.search(clause_prefix))
            # Bare exact model ID only matches if the entire prompt is essentially just that ID (not prose mentioning it)
            is_bare_exact = (not is_overnight_only) and kw.lower() == mid.lower() and len(cleaned.strip()) <= len(kw) + 4
            is_question_around = "?" in cleaned[max(0, m.start() - 60) : min(len(cleaned), m.end() + 60)]
            if is_question_around and not has_directive:
                continue
            if has_directive or is_bare_exact:
                return mid, kw
    return None, None


# ---------------------------------------------------------------------------
# Unified token & media footprint estimation (fixes base64 inflation & 0-token bugs)
# ---------------------------------------------------------------------------

@dataclass
class RequestFootprint:
    input_tokens: int
    media_tokens: int
    total_prompt_tokens: int
    output_allowance: int
    total_footprint_tokens: int
    modalities: set[str] = field(default_factory=lambda: {"text"})
    n_images: int = 0
    n_videos: int = 0
    has_tools: bool = False


def extract_text_and_media(content: Any) -> tuple[str, int, int]:
    """Extract plain text and count (images, videos) without stringifying base64 payloads."""
    if isinstance(content, str):
        # Detect inline data URI references without inflating base64
        if content.startswith("data:image/"):
            return "", 1, 0
        if content.startswith("data:video/"):
            return "", 0, 1
        return content, 0, 0
    if isinstance(content, list):
        texts: list[str] = []
        n_img = 0
        n_vid = 0
        for part in content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").strip().lower()
            if ptype in ("text", "input_text", "output_text"):
                texts.append(str(part.get("text") or ""))
            elif ptype in ("image_url", "image", "input_image"):
                n_img += 1
            elif ptype in ("video_url", "video", "input_video"):
                n_vid += 1
            else:
                # Check nested url/mime hints for data:image/ or data:video/
                url_obj = part.get("image_url") or part.get("video_url") or part.get("url") or ""
                url_str = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj or "")
                mime = str(part.get("mime_type") or part.get("media_type") or "").lower()
                if url_str.startswith("data:video/") or mime.startswith("video/"):
                    n_vid += 1
                elif url_str.startswith("data:image/") or mime.startswith("image/"):
                    n_img += 1
                elif "text" in part and isinstance(part["text"], str):
                    texts.append(part["text"])
        return "\n".join(texts), n_img, n_vid
    if isinstance(content, dict):
        return extract_text_and_media([content])
    return "", 0, 0


def inspect_request_media_and_tokens(
    messages: list[dict[str, Any]] | None,
    *,
    tools: list[dict[str, Any]] | None = None,
    requested_max_tokens: int | None = None,
    chars_per_token: float = 3.1,
) -> RequestFootprint:
    """Estimate request prompt tokens, media tokens, required modalities, and total context footprint."""
    text_chars = 0
    n_img = 0
    n_vid = 0
    msgs = messages or []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        txt, ni, nv = extract_text_and_media(m.get("content"))
        text_chars += len(txt) + 24
        n_img += ni
        n_vid += nv
        if m.get("tool_calls"):
            try:
                text_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
            except Exception:
                text_chars += len(str(m["tool_calls"]))
    if tools:
        try:
            text_chars += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            text_chars += len(str(tools))

    input_tokens = int(math.ceil(text_chars / max(1.0, chars_per_token))) + (8 * len(msgs))
    media_tokens = (n_img * IMAGE_TOKENS_EST) + (n_vid * VIDEO_TOKENS_EST)
    total_prompt_tokens = input_tokens + media_tokens
    output_allowance = (
        max(MIN_OUTPUT_ALLOWANCE, int(requested_max_tokens))
        if (requested_max_tokens is not None and int(requested_max_tokens) > 0)
        else MIN_OUTPUT_ALLOWANCE
    )
    total_footprint = total_prompt_tokens + output_allowance + CONTEXT_SAFETY_MARGIN
    mods = {"text"}
    if n_img > 0:
        mods.add("image")
    if n_vid > 0:
        mods.add("video")
    return RequestFootprint(
        input_tokens=input_tokens,
        media_tokens=media_tokens,
        total_prompt_tokens=total_prompt_tokens,
        output_allowance=output_allowance,
        total_footprint_tokens=total_footprint,
        modalities=mods,
        n_images=n_img,
        n_videos=n_vid,
        has_tools=bool(tools),
    )


def resolve_context_promotion(
    catalog: ModelCatalog,
    model_id: str,
    footprint: RequestFootprint,
    *,
    prev_promoted_model: str | None = None,
) -> tuple[str, str | None]:
    """Apply modality and context promotion with hysteresis and physical fit checks.

    Returns (final_model_id, promotion_reason_or_None).
    """
    cid = catalog.resolve_id(model_id) or model_id
    rec = catalog.get(cid)
    if not rec:
        return cid, None

    # 1. Vision promotion (e.g., mistral5-nano + image -> mistral5-nano-vision ONLY if it fits!)
    prom_reasons: list[str] = []
    if "image" in footprint.modalities and "image" not in catalog.modalities_of(cid):
        v_target = rec.get("vision_promote_to")
        if v_target:
            v_rec = catalog.get(v_target)
            v_max = int(rec.get("vision_promote_max_tokens") or (v_rec.get("ctx", 262144) - CONTEXT_SAFETY_MARGIN if v_rec else 220000))
            v_ctx = catalog.ctx_of(v_target, 262144)
            if footprint.total_prompt_tokens <= v_max and footprint.total_footprint_tokens <= v_ctx:
                return str(v_target), f"vision_promote({cid}->{v_target}, toks={footprint.total_prompt_tokens})"
            # Prompt too large for 256K vision target -> pick highest-rank vision-capable model on same node that fits
            # (or can itself promote to a 1M variant that fits!)
            node = rec.get("node")
            alt_vis = []
            for m in catalog.all_models().values():
                if m.get("node") != node or not m.get("auto_selectable"):
                    continue
                if not footprint.modalities.issubset(set(m.get("modalities") or ["text"])):
                    continue
                m_ctx = int(m.get("ctx") or 0)
                p2 = m.get("promote_to")
                p2_ctx = catalog.ctx_of(p2, 0) if p2 else 0
                if footprint.total_footprint_tokens <= max(m_ctx, p2_ctx):
                    alt_vis.append(m)
            if alt_vis:
                alt_vis.sort(key=lambda x: (-int(x.get("rank") or 0), int(x.get("ctx") or 0)))
                chosen = str(alt_vis[0]["id"])
                prom_reasons.append(f"vision_overflow_promote({cid}->{chosen}, toks={footprint.total_prompt_tokens})")
                cid = chosen
                rec = catalog.get(cid) or rec

    # 2. Long-context promotion with hysteresis (e.g. 512K -> 1M at >420K, drop back only <360K)
    p_target = rec.get("promote_to")
    if p_target and catalog.get(p_target):
        hi = int(rec.get("promote_threshold_tokens") or int(rec.get("ctx", 524288) * 0.80))
        lo = int(rec.get("promote_hysteresis_tokens") or int(hi * 0.85))
        phys_ctx = int(rec.get("ctx") or 524288)
        needs_fit_promote = footprint.total_footprint_tokens > phys_ctx
        was_promoted = (prev_promoted_model == p_target)
        if footprint.total_prompt_tokens > hi or needs_fit_promote or (was_promoted and footprint.total_prompt_tokens >= lo):
            why = "hysteresis_hold" if (was_promoted and footprint.total_prompt_tokens <= hi and not needs_fit_promote) else "context_expand"
            prom_reasons.append(f"{why}({cid}->{p_target}, footprint={footprint.total_footprint_tokens})")
            return str(p_target), "+".join(prom_reasons)

    return cid, ("+".join(prom_reasons) if prom_reasons else None)


# ---------------------------------------------------------------------------
# Unified availability parser (fixes gateway.tier_4090, remote M5, PS5 ok, offline)
# ---------------------------------------------------------------------------

def normalize_cluster_state(
    monitor_state: dict[str, Any] | None,
    mac_ok: bool = True,
    mac_info: dict[str, Any] | None = None,
    *,
    gateway_offline: bool = False,
    catalog: ModelCatalog | None = None,
    is_macos_client: bool = True,
) -> dict[str, Any]:
    """Normalize live cluster availability from /monitor/state + optional local Mac check."""
    cat = catalog or ModelCatalog()
    ms = monitor_state if isinstance(monitor_state, dict) else None
    nodes = (ms.get("nodes") or {}) if ms else {}
    gw_block = (ms.get("gateway") or {}) if ms else {}
    tier_4090 = str(gw_block.get("tier_4090") or (ms.get("tier_4090") if ms else "") or "").strip().lower()
    sf = gw_block.get("status_file") if isinstance(gw_block.get("status_file"), dict) else {}
    sf_activity = str(sf.get("activity") or "").strip().lower()

    # --- RTX 4090 ---
    n4 = nodes.get("rtx4090") if isinstance(nodes.get("rtx4090"), dict) else {}
    if gateway_offline:
        r4090 = {
            "available": False, "gaming": False, "state": "offline", "stale": False,
            "wakeable": False, "active_model": None, "loaded": False, "asleep": False,
            "slots_total": 0, "slots_active": 0, "queued": 0, "n_ctx": 0,
        }
    elif ms is None:
        r4090 = {
            "available": True, "gaming": False, "state": "unknown", "stale": True,
            "wakeable": False, "active_model": None, "loaded": False, "asleep": False,
            "slots_total": 0, "slots_active": 0, "queued": 0, "n_ctx": 0,
        }
    else:
        st4 = str(n4.get("state") or "").strip().lower()
        stale4 = bool(n4.get("stale")) or st4 == "stale"
        # Distinguish offline vs gaming vs stale cleanly!
        gaming4 = (
            bool(n4.get("gaming"))
            or st4 == "gaming"
            or tier_4090 == "gaming"
            or sf_activity == "gaming"
        )
        if not st4:
            if gaming4:
                st4 = "gaming"
            elif n4.get("ok") is False or n4.get("online") is False or tier_4090 in ("offline", "down") or sf_activity == "offline":
                st4 = "offline"
            elif n4.get("loaded") is False:
                st4 = "idle_unloaded"
            else:
                st4 = "available"
        wakeable4 = bool(n4.get("wakeable")) or st4 == "idle_unloaded"
        if isinstance(n4.get("available"), bool):
            avail4 = bool(n4["available"]) and not gaming4 and st4 != "offline"
        else:
            avail4 = st4 in ("available", "idle_unloaded") and not gaming4
        raw_m4 = n4.get("active_model") or n4.get("loaded_model") or n4.get("model")
        loaded4 = bool(n4.get("loaded", st4 == "available"))
        asleep4 = bool(n4.get("asleep", False))
        active4 = cat.normalize_backend_model("rtx4090", raw_m4, exact_only=True) if (loaded4 or asleep4) else None
        live4 = n4.get("live") if isinstance(n4.get("live"), dict) else {}
        slots_tot4 = int(live4.get("total_slots") or n4.get("slots_total") or (cat.slots_of(active4) if active4 else 0))
        slots_act4 = int(live4.get("active_slots") or n4.get("slots_active") or 0)
        queued4 = int(live4.get("queued") or n4.get("queued") or 0)
        n_ctx4 = int(n4.get("n_ctx") or (cat.ctx_of(active4) if active4 else 0))
        r4090 = {
            "available": avail4,
            "gaming": gaming4,
            "leased": bool(n4.get("leased", False)),
            "lease_profile": n4.get("lease_profile"),
            "lease_run_id": n4.get("lease_run_id"),
            "state": st4,
            "stale": stale4,
            "wakeable": wakeable4,
            "active_model": active4,
            "loaded": loaded4,
            "asleep": asleep4,
            "slots_total": slots_tot4,
            "slots_active": slots_act4,
            "queued": queued4,
            "n_ctx": n_ctx4,
            "models": n4.get("models") if isinstance(n4.get("models"), list) else [],
        }

    # --- RTX 3080 ---
    n3 = nodes.get("rtx3080") if isinstance(nodes.get("rtx3080"), dict) else {}
    if gateway_offline:
        r3080 = {
            "available": False, "gaming": False, "state": "offline", "stale": False,
            "wakeable": False, "active_model": None, "profile": None, "loaded": False,
            "slots_total": 0, "slots_active": 0, "n_ctx": 0, "vision": False,
        }
    elif ms is None:
        r3080 = {
            "available": True, "gaming": False, "state": "unknown", "stale": True,
            "wakeable": False, "active_model": None, "profile": None, "loaded": False,
            "slots_total": 0, "slots_active": 0, "n_ctx": 0, "vision": True,
        }
    else:
        st3 = str(n3.get("state") or "").strip().lower()
        stale3 = bool(n3.get("stale")) or st3 == "stale"
        gaming3 = bool(n3.get("gaming")) or st3 == "gaming"
        if not st3:
            if gaming3:
                st3 = "gaming"
            elif n3.get("ok") is False or n3.get("online") is False:
                st3 = "offline"
            elif n3.get("loaded") is False:
                st3 = "idle_unloaded"
            else:
                st3 = "available"
        wakeable3 = bool(n3.get("wakeable")) or st3 == "idle_unloaded"
        if isinstance(n3.get("available"), bool):
            avail3 = bool(n3["available"]) and not gaming3 and st3 != "offline"
        else:
            avail3 = st3 in ("available", "idle_unloaded") and not gaming3
        live3 = n3.get("live") if isinstance(n3.get("live"), dict) else {}
        prof3 = str(n3.get("profile") or "").strip().lower() or None
        slots_tot3 = int(n3.get("slots_total") or live3.get("total_slots") or 0)
        slots_act3 = int(n3.get("slots_active") or live3.get("active_slots") or 0)
        n_ctx3 = int(n3.get("n_ctx") or 0)
        loaded3 = bool(n3.get("loaded", st3 == "available"))
        raw_m3 = n3.get("active_model") or n3.get("model_id") or n3.get("model")
        active3 = cat.normalize_backend_model("rtx3080", raw_m3, profile=prof3, n_ctx=n_ctx3, slots=slots_tot3) if (loaded3 or prof3) else None
        if active3 is None and loaded3 and (raw_m3 or prof3):
            raw_s3 = str(raw_m3 or "").strip()
            active3 = (
                raw_s3
                if (raw_s3 and cat.get(raw_s3) is None)
                else (f"qwen4-3080-{prof3}" if prof3 else f"{raw_s3}-legacy-{slots_tot3}x{n_ctx3}")
            ) or None
        vis3 = n3.get("vision")
        vis3_ok = bool(vis3.get("available")) if isinstance(vis3, dict) else bool(vis3)
        r3080 = {
            "available": avail3,
            "gaming": gaming3,
            "leased": bool(n3.get("leased", False)),
            "lease_profile": n3.get("lease_profile"),
            "lease_run_id": n3.get("lease_run_id"),
            "state": st3,
            "stale": stale3,
            "wakeable": wakeable3,
            "active_model": active3 if loaded3 else None,
            "configured_model": active3,
            "profile": prof3,
            "loaded": loaded3,
            "slots_total": slots_tot3,
            "slots_active": slots_act3,
            "n_ctx": n_ctx3,
            "vision": vis3_ok,
        }

    # --- Apple M5 Pro (uses BOTH remote nodes["m5pro"] and local mac_info!) ---
    nm5 = nodes.get("m5pro") if isinstance(nodes.get("m5pro"), dict) else {}
    minfo = dict(mac_info or {})
    if nm5 and not gateway_offline:
        remote_ok = bool(nm5.get("ok")) and bool(nm5.get("ready", True))
        mem = nm5.get("memory") if isinstance(nm5.get("memory"), dict) else {}
        pressure = str(mem.get("system_pressure") or mem.get("pressure") or "").lower()
        remote_low_ram = pressure == "critical"
        m5_avail = (remote_ok and not remote_low_ram) if not is_macos_client else (bool(mac_ok) and remote_ok and not remote_low_ram)
        m5_state = "available" if m5_avail else ("low_ram" if remote_low_ram else "offline")
        m5_vis = bool(nm5.get("vision")) if isinstance(nm5.get("vision"), bool) else False
        m5 = {
            "available": m5_avail,
            "leased": bool(nm5.get("leased", False)),
            "lease_profile": nm5.get("lease_profile"),
            "lease_run_id": nm5.get("lease_run_id"),
            "state": m5_state,
            "active_model": cat.normalize_backend_model("m5_pro", nm5.get("active_model") or nm5.get("model")) or cat.default_model_for_node("m5_pro"),
            "profile": str(nm5.get("profile") or "1m"),
            "slots_total": int(nm5.get("slots_total") or 1),
            "slots_active": int(nm5.get("slots_active") or 0),
            "queued": int(nm5.get("queued") or 0),
            "n_ctx": int(nm5.get("max_context") or 1048576),
            "vision": m5_vis,
            "avg_decode_tok_s": nm5.get("avg_decode_tok_s"),
            "prefill_tok_s": nm5.get("prefill_tok_s"),
            **minfo,
        }
    else:
        m5_low_ram = (
            str(minfo.get("splash_system_pressure") or "").lower() == "critical"
            or int(minfo.get("splash_waiting_memory") or 0) > 0
            or (minfo.get("free_pct") is not None and minfo.get("free_pct") < minfo.get("min_free_pct", 15))
        )
        m5_avail = bool(mac_ok) and (is_macos_client or gateway_offline is False)
        if not is_macos_client and not nm5:
            m5_avail = False
        m5_state = "available" if m5_avail else ("low_ram" if m5_low_ram else "offline")
        m5 = {
            "available": m5_avail,
            "leased": bool(nm5.get("leased", False)),
            "lease_profile": nm5.get("lease_profile"),
            "lease_run_id": nm5.get("lease_run_id"),
            "state": m5_state,
            "active_model": cat.default_model_for_node("m5_pro") if m5_avail else None,
            "profile": "1m",
            "slots_total": 1,
            "slots_active": 0,
            "queued": 0,
            "n_ctx": 1048576,
            "vision": False,
            **minfo,
        }

    # --- PS5 (reads `ok`, `online`, `state`) ---
    nps5 = nodes.get("ps5") if isinstance(nodes.get("ps5"), dict) else {}
    if gateway_offline or ms is None:
        ps5_avail = False
    elif not nps5:
        ps5_avail = False
    else:
        ps5_avail = (
            nps5.get("ok") is not False
            and nps5.get("online") is not False
            and str(nps5.get("state") or "").lower() not in ("offline", "down")
        )
    ps5 = {
        "available": bool(ps5_avail),
        "state": "available" if ps5_avail else "offline",
        "slots_total": int(nps5.get("slots_total") or 1) if nps5 else 1,
        "slots_active": int(nps5.get("slots_active") or 0) if nps5 else 0,
    }

    raw_leases = ms.get("leases") if isinstance(ms, dict) and isinstance(ms.get("leases"), dict) else {}
    return {
        "rtx4090": r4090,
        "rtx3080": r3080,
        "m5_pro": m5,
        "ps5": ps5,
        "tier_4090": tier_4090,
        "monitor_ok": ms is not None,
        "direct_local_splash": bool(gateway_offline and m5["available"]),
        "leases": dict(raw_leases),
    }


# ---------------------------------------------------------------------------
# Unified Pure-Python Candidate Filter & Utility Scorer
# ---------------------------------------------------------------------------

@dataclass
class RouteRequest:
    user_text: str = ""
    footprint: RequestFootprint = field(default_factory=lambda: inspect_request_media_and_tokens([]))
    allow_apex: bool = True
    allow_extreme: bool = False
    difficulty: str = "standard"          # "trivial" | "standard" | "frontier" | "extreme" | "unknown"
    difficulty_confidence: float = 1.0    # PS5 probability for swap hysteresis
    ui_visual: bool = False
    multi_file: bool = False
    is_batch: bool = False
    explicit_model: str | None = None
    session_model: str | None = None
    session_promoted_model: str | None = None
    client_role: str = "interactive"      # "interactive" | "hermes" | "batch" | "overnight"
    requested_effort: str | None = None
    run_id: str = ""


@dataclass
class RouteDecision:
    model: str
    profile: str
    node: str
    effort: str
    hard_coding: bool
    reason: str
    base_model: str = ""
    promotion_applied: str | None = None
    ranked_candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unavailable: bool = False


def _node_for_cluster_key(node: str) -> str:
    return {"rtx4090": "rtx4090", "rtx3080": "rtx3080", "m5_pro": "m5_pro", "ps5": "ps5"}.get(node, node)


def _active_lease_for_node(
    leases: dict[str, Any] | None,
    node: str,
    cluster: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if leases:
        for lease in leases.values():
            if isinstance(lease, dict) and lease.get("node") == node:
                return lease
    if isinstance(cluster, dict):
        cl_leases = cluster.get("leases")
        if isinstance(cl_leases, dict):
            for lease in cl_leases.values():
                if isinstance(lease, dict) and lease.get("node") == node:
                    return lease
        nst = cluster.get(_node_for_cluster_key(node))
        if isinstance(nst, dict) and nst.get("leased"):
            return {
                "node": node,
                "profile": str(nst.get("lease_profile") or nst.get("profile") or "__leased__"),
                "run_id": str(nst.get("lease_run_id") or "__external_lease__"),
                "leased": True,
            }
    return None


def is_known_managed_3080_model_id(
    catalog: ModelCatalog,
    model_id: str | None,
    arch: str | None = "",
    *,
    allow_empty: bool = True,
) -> bool:
    """Strict catalog-driven check: True ONLY for exact managed Strata 3080 IDs/aliases (or exact legacy 64k/legacy-NxM).

    Zero hardcoded model names or fuzzy stems: foreign models (`custom-70b`, `custom/qwen4-3080`,
    `qwen4-3080-custom-72b`, `mistral5-3080-finetune`, `my-nemochonk-nano-finetune`, or cross-node 4090 models
    reported on the 3080) always return False. When `allow_empty=False` (loaded=True checks), blank and
    no-model markers (`none`, `null`, `unloaded`, `idle`) also return False.
    """
    raw = str(model_id or "").strip()
    if not raw:
        return bool(allow_empty)
    low = raw.lower()
    if low in ("none", "null", "unloaded", "idle"):
        return bool(allow_empty)
    if ("rtx3080", low) in catalog._backend_to_canonical:
        return True
    # Exact raw catalog ID lookup only (never call resolve_id, which strips client prefixes like openai/ or gateway/!)
    rec = catalog._models.get(raw)
    if rec and not rec.get("unknown_live") and rec.get("node") == "rtx3080":
        return True
    al = catalog._alias_to_canonical.get(low)
    if al and catalog.node_of(al) == "rtx3080":
        return True
    # Only permit exact legacy managed profile IDs (`<backend_model>-64k` or `<backend_model>-legacy-<slots>x<ctx>`)
    managed_backends = {
        str(mrec.get("backend_model") or "").strip().lower()
        for mrec in catalog._models.values()
        if mrec.get("node") == "rtx3080" and not mrec.get("unknown_live") and mrec.get("backend_model")
    }
    for bm in managed_backends:
        if low == f"{bm}-64k" or re.fullmatch(re.escape(bm) + r"-legacy-\d+x\d+", low):
            return True
    return False


def _is_unknown_live_model(catalog: ModelCatalog, warm_model: str | None, node: str) -> bool:
    """True when `warm_model` is an uncatalogued/foreign or wrong-node live model that auto-routing must never evict (Hard Rule B10)."""
    if not warm_model:
        return False
    # Check raw managed 3080 identity BEFORE resolve_id/catalog.get so client prefixes (openai/, gateway/) stay foreign!
    if node == "rtx3080":
        if not is_known_managed_3080_model_id(catalog, warm_model):
            return True
        if re.search(r"-(?:64k|legacy-\d+x\d+)$", str(warm_model).strip().lower()):
            return False
        rec3 = catalog._models.get(warm_model)
        if rec3 is not None:
            return bool(rec3.get("unknown_live")) or rec3.get("node") != "rtx3080"
        return False
    rec = catalog.get(warm_model)
    if rec is not None:
        if rec.get("unknown_live"):
            return True
        if node and rec.get("node") != node:
            return True
        return False
    return True


def is_model_eligible(
    catalog: ModelCatalog,
    model_id: str | None,
    cluster: dict[str, Any] | None,
    *,
    leases: dict[str, Any] | None = None,
    run_id: str = "",
    prompt_tokens: int = 0,
    prompt_chars: int = 0,
    headroom_tokens: int = 2048,
    modalities: set[str] | None = None,
    require_tools: bool = False,
    allow_busy_3080_swap: bool = False,
    allow_swap_active_node: bool = False,
    allow_evict_unknown: bool = False,
    allow_evict_overnight: bool = False,
    check_packing_cap: bool = False,
) -> bool:
    """Single-source-of-truth eligibility check shared by router, solver, auditor, and topology planner."""
    if not model_id:
        return False
    cid = catalog.resolve_id(model_id) or str(model_id)
    rec = catalog.get(cid)
    if not rec or rec.get("unknown_live"):
        return False
    node = str(rec.get("node") or "")
    nst = (cluster or {}).get(_node_for_cluster_key(node)) or {} if isinstance(cluster, dict) else {}
    if isinstance(cluster, dict) and node:
        if not nst.get("available"):
            return False
    if modalities:
        if not modalities.issubset(catalog.modalities_of(cid)):
            return False
        if node == "m5_pro" and "image" in modalities and not nst.get("vision", False):
            return False
    if require_tools and not rec.get("supports_tools", True):
        return False
    ctx = catalog.ctx_of(cid)
    if prompt_tokens > 0 and (prompt_tokens + headroom_tokens) > ctx:
        return False
    if check_packing_cap and prompt_chars > 0 and prompt_chars > int(ctx * 2.2):
        return False
    if isinstance(cluster, dict) and node:
        want_prof = str(rec.get("profile") or "")
        lease_n = _active_lease_for_node(leases, node, cluster)
        if lease_n and (lease_n.get("profile") or lease_n.get("leased")):
            same_owner = bool(run_id and lease_n.get("run_id") and lease_n.get("run_id") == run_id)
            if lease_n.get("profile") != want_prof and not same_owner:
                return False
            if catalog.slots_of(cid) == 1 and not same_owner:
                return False
        warm_m = nst.get("active_model")
        warm_unknown = bool(warm_m and _is_unknown_live_model(catalog, str(warm_m), node))
        warm_prof = "" if warm_unknown else ((catalog.profile_of(warm_m) if warm_m else "") or str(nst.get("profile") or ""))
        same_prof = bool(not warm_unknown and warm_m and (warm_m == cid or (warm_prof and warm_prof == want_prof)))
        needs_swap = bool(warm_m and not same_prof)
        slots_act = int(nst.get("slots_active") or 0)
        if node == "rtx3080":
            if warm_m and _is_unknown_live_model(catalog, str(warm_m), "rtx3080") and not allow_evict_unknown:
                return False
            if slots_act > 0 and (warm_m or nst.get("profile")):
                rec3 = catalog.get(warm_m) if warm_m else None
                if warm_unknown or not (rec3 and not rec3.get("unknown_live") and catalog.node_of(warm_m) == "rtx3080"):
                    return False
        if needs_swap and _is_unknown_live_model(catalog, warm_m, node) and not allow_evict_unknown:
            return False
        if needs_swap and warm_m and catalog.is_overnight_only(warm_m) and not allow_evict_overnight:
            return False
        if needs_swap and slots_act > 0:
            if not (allow_swap_active_node or (node == "rtx3080" and allow_busy_3080_swap)):
                return False
    return True


def select_route(
    req: RouteRequest,
    catalog: ModelCatalog,
    cluster: dict[str, Any],
    *,
    telemetry: dict[str, dict[str, Any]] | None = None,
    leases: dict[str, Any] | None = None,
) -> RouteDecision:
    """Unified catalog-driven candidate filter & utility scorer shared by gateway and solver."""
    tel = telemetry or {}
    fp = req.footprint
    warnings: list[str] = []

    # 1. Resolve explicit model directive (either passed explicitly or parsed with negation guard)
    explicit_id = catalog.resolve_id(req.explicit_model) if req.explicit_model else None
    explicit_kw = None
    if not explicit_id and req.allow_apex and req.user_text:
        explicit_id, explicit_kw = detect_explicit_model_request(req.user_text, catalog)

    # 2. Compute effective difficulty & target rank
    diff = str(req.difficulty or "standard").strip().lower()
    if diff == "unknown":
        # Timeout/unknown means start cheap, verify, escalate!
        diff = "standard"
        warnings.append("classifier_unknown_defaulted_standard")
    hard_coding = diff in ("frontier", "extreme")

    # 3. Check session affinity (reuse session model ONLY if every routing & capacity invariant holds)
    stay, needs_upgrade, offload_recovered = None, False, False
    if (
        not explicit_id
        and req.session_model
        and not req.is_batch
    ):
        s_cid = catalog.resolve_id(req.session_model)
        if s_cid:
            s_cid_p, prom_why = resolve_context_promotion(
                catalog, s_cid, fp, prev_promoted_model=req.session_promoted_model
            )
            s_rec = catalog.get(s_cid_p)
            if s_rec:
                s_node = str(s_rec.get("node") or "")
                s_st = cluster.get(_node_for_cluster_key(s_node)) or {}
                s_mods = catalog.modalities_of(s_cid_p)
                s_fits = fp.total_footprint_tokens <= catalog.ctx_of(s_cid_p)
                s_tools_ok = (not fp.has_tools) or bool(s_rec.get("supports_tools", True))
                s_overnight_ok = (not s_rec.get("overnight_only")) or req.allow_extreme
                s_daily_ok = req.allow_apex or not (int(s_rec.get("rank") or 1) >= 4 or s_rec.get("preserve_warm"))
                # A chat that was sent elsewhere may go back once the primary 4090 is online and idle
                r4_st = cluster.get("rtx4090") or {}
                offload_recovered = (
                    s_node in ("rtx3080", "m5_pro")
                    and bool(r4_st.get("available"))
                    and int(r4_st.get("slots_active") or 0) == 0
                )
                s_warm_m = s_st.get("active_model")
                s_warm_unknown = bool(s_warm_m and s_warm_m != s_cid_p and _is_unknown_live_model(catalog, s_warm_m, s_node))
                s_warm_prof = "" if s_warm_unknown else (catalog.profile_of(s_warm_m) if s_warm_m else (s_st.get("profile") or ""))
                s_eff_prof = str(s_rec.get("profile") or "")
                s_needs_swap = bool(s_warm_m and s_warm_m != s_cid_p and (s_warm_unknown or s_warm_prof != s_eff_prof))
                s_slots_act = int(s_st.get("slots_active") or 0)
                s_swap_blocked = s_needs_swap and s_slots_act > 0
                s_unknown_blocked = s_warm_unknown
                s_cb_open = bool((tel.get(s_cid_p) or {}).get("circuit_open"))
                needs_upgrade = (
                    req.allow_apex
                    and diff == "frontier"
                    and req.difficulty_confidence >= SWAP_CONFIDENCE_THRESHOLD
                    and catalog.rank_of(s_cid_p) < 4
                )
                lease_n = _active_lease_for_node(leases, s_node, cluster)
                lease_conflict = False
                if lease_n and (lease_n.get("profile") or lease_n.get("leased")):
                    same_owner = bool(req.run_id and lease_n.get("run_id") and lease_n.get("run_id") == req.run_id)
                    if lease_n.get("profile") != s_eff_prof:
                        lease_conflict = not same_owner
                    elif catalog.slots_of(s_cid_p) == 1 and not same_owner:
                        lease_conflict = True
                if (
                    s_st.get("available")
                    and fp.modalities.issubset(s_mods)
                    and s_fits
                    and s_tools_ok
                    and s_overnight_ok
                    and s_daily_ok
                    and not s_swap_blocked
                    and not s_unknown_blocked
                    and not s_cb_open
                    and not lease_conflict
                ):
                    eff = _pick_effort(catalog, s_cid_p, hard_coding, req.requested_effort)
                    stay = RouteDecision(
                        model=s_cid_p,
                        base_model=s_cid,
                        profile=catalog.profile_of(s_cid_p),
                        node=s_node,
                        effort=eff,
                        hard_coding=hard_coding,
                        reason=f"session_affinity({s_cid_p}, diff={diff})",
                        promotion_applied=prom_why,
                        warnings=warnings,
                    )
                    if not (needs_upgrade or offload_recovered):
                        return stay

    # 4. Evaluate every candidate model from the catalog (zero hardcoded model IDs!)
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for mid, rec in catalog.all_models().items():
        if rec.get("kind") in ("auto", "jev") or rec.get("tier") == "decision":
            continue
        if mid in seen_ids:
            continue
        seen_ids.add(mid)

        is_explicit = (explicit_id == mid)
        node = str(rec.get("node") or "")
        nst = cluster.get(_node_for_cluster_key(node)) or {}
        if not nst.get("available"):
            continue

        warm_model = nst.get("active_model")
        warm_unknown = bool(warm_model and warm_model != mid and _is_unknown_live_model(catalog, warm_model, node))
        warm_loaded = bool(nst.get("loaded"))
        warm_asleep = bool(nst.get("asleep"))
        warm_profile = "" if warm_unknown else (catalog.profile_of(warm_model) if warm_model else (nst.get("profile") or ""))
        pre_same_profile = bool(not warm_unknown and warm_model and (warm_model == mid or (warm_profile and warm_profile == rec.get("profile"))))

        # Overnight-only / experimental models (e.g. DeepSeek UD-IQ1_M) NEVER enter auto routing via warm reuse!
        if rec.get("overnight_only") and not (is_explicit or req.allow_extreme):
            continue

        # Non-auto-selectable models only enter if explicitly requested OR already warm & allow_auto_reuse
        if not rec.get("auto_selectable", False) and not is_explicit:
            if not (pre_same_profile and warm_loaded and rec.get("allow_auto_reuse", False)):
                if not (rec.get("overnight_only") and req.allow_extreme):
                    continue

        # Apply context/vision promotion BEFORE post-promotion eligibility, daily guard, and swap scoring!
        eff_mid, prom_why = resolve_context_promotion(
            catalog, mid, fp, prev_promoted_model=req.session_promoted_model
        )
        eff_rec = catalog.get(eff_mid) or rec

        if eff_rec.get("overnight_only") and not (is_explicit or req.allow_extreme):
            continue

        # Daily mode forbids cold-swapping or promoting into heavy/preserve_warm models
        if not req.allow_apex and (int(eff_rec.get("rank") or 1) >= 4 or eff_rec.get("preserve_warm")):
            if not is_explicit:
                continue

        eff_mods = catalog.modalities_of(eff_mid)
        if not fp.modalities.issubset(eff_mods):
            continue
        if fp.has_tools and not eff_rec.get("supports_tools", True):
            continue

        eff_ctx = catalog.ctx_of(eff_mid)
        if fp.total_footprint_tokens > eff_ctx:
            continue

        # Physical swap-safety & lease checks on `node` using POST-PROMOTION `eff_profile`!
        eff_profile = str(eff_rec.get("profile") or "")
        eff_same_profile = bool(not warm_unknown and warm_model and (warm_model == eff_mid or (warm_profile and warm_profile == eff_profile)))
        slots_act = int(nst.get("slots_active") or 0)
        slots_tot = int(nst.get("slots_total") or (catalog.slots_of(warm_model) if (warm_model and not warm_unknown) else catalog.slots_of(eff_mid)))
        needs_swap = bool(warm_model and not eff_same_profile)

        # Hard rule B8: NEVER swap a node while ANY request is in flight!
        if needs_swap and slots_act > 0:
            continue

        # Hard rule B10: NEVER auto-evict an unknown loaded model!
        if warm_unknown:
            if not is_explicit:
                continue

        # Active lease check: never evict a leased profile, and never hijack another run's exclusive 1-slot lease!
        lease_n = _active_lease_for_node(leases, node, cluster)
        if lease_n and (lease_n.get("profile") or lease_n.get("leased")):
            same_owner = bool(req.run_id and lease_n.get("run_id") and lease_n.get("run_id") == req.run_id)
            if lease_n.get("profile") != eff_profile:
                if not same_owner:
                    continue
            elif catalog.slots_of(eff_mid) == 1 and not same_owner:
                continue

        # Single-slot warm preservation (e.g. DeepSeek/Nano/Glimmer-1M):
        # Strongly penalize evicting an idle unleased single-slot heavy model so M5/3080 always absorb
        # light/standard traffic, while still allowing exclusive modalities (e.g. video) or last-node-standing.
        # Active leases (above) and in-flight slots (slots_act > 0) remain hard-blocked.
        warm_rec = catalog.get(warm_model) if warm_model else None
        preserve_penalty = 0.0
        if needs_swap and warm_rec:
            warm_is_overnight = bool(warm_rec.get("overnight_only"))
            warm_is_single_preserve = bool(warm_rec.get("preserve_warm")) and catalog.slots_of(warm_model) == 1
            if warm_is_overnight and not is_explicit:
                preserve_penalty -= 10.0
            elif warm_is_single_preserve and diff in ("trivial", "standard") and not is_explicit and not req.is_batch:
                preserve_penalty -= 6.0

        # Multi-slot saturation check on same profile
        full = eff_same_profile and 0 < slots_tot <= slots_act
        if full and not is_explicit:
            queue_s = 12.0
        else:
            queue_s = (slots_act / max(1, slots_tot)) * 2.0 if eff_same_profile else 0.0

        # Swap delay (using POST-PROMOTION eff_same_profile!)
        t_stat = tel.get(eff_mid) or {}
        if eff_same_profile and warm_loaded and not warm_asleep:
            swap_s = 0.0
        elif eff_same_profile and warm_asleep:
            swap_s = max(2.0, float(eff_rec.get("cold_load_s") or 4.0) * 0.4)
        else:
            swap_s = float(t_stat.get("ewma_swap_s") if t_stat.get("ewma_swap_s") is not None else eff_rec.get("cold_load_s", 5.0))

        # Probability hysteresis: require >= SWAP_CONFIDENCE_THRESHOLD to pay a weight swap off a warm model for frontier
        if (
            needs_swap
            and not is_explicit
            and diff == "frontier"
            and req.difficulty_confidence < SWAP_CONFIDENCE_THRESHOLD
            and int(eff_rec.get("rank") or 1) >= 4
        ):
            continue

        # Compute expected completion time (incorporating output ratio like Glimmer's 0.35x!)
        dec_tps = float(t_stat.get("ewma_decode_tps") or eff_rec.get("est_decode_tps") or 80.0)
        pre_tps = float(t_stat.get("ewma_prefill_tps") or eff_rec.get("est_prefill_tps") or 1500.0)
        out_ratio = float(eff_rec.get("est_output_ratio") or 1.0)
        base_out = 180.0 if diff == "trivial" else (900.0 if diff == "standard" else 2200.0)
        exp_out = base_out * out_ratio
        exp_time_s = queue_s + swap_s + (fp.total_prompt_tokens / max(1.0, pre_tps)) + (exp_out / max(1.0, dec_tps))

        # Quality & tier fit score
        rank = int(eff_rec.get("rank") or 1)
        tier_score = 0.0
        if is_explicit:
            tier_score += 100.0
        elif diff == "trivial":
            is_single_preserve = bool(eff_rec.get("preserve_warm")) and catalog.slots_of(eff_mid) == 1
            tier_score += 2.0 if (rank <= 3 and not is_single_preserve) else -3.0
        elif diff == "standard":
            if "video" in fp.modalities or (req.ui_visual and "ui_visual" in (eff_rec.get("roles") or [])):
                tier_score += 4.0 if rank == 3 else (2.0 if rank <= 2 else 0.5)
            elif "image" in fp.modalities:
                tier_score += 3.5 if rank == 3 else (2.5 if rank == 1 else 1.5)
            else:
                tier_score += 2.5 if rank in (1, 2) else (2.2 if rank == 3 else 0.5)
        elif diff in ("frontier", "extreme"):
            if rank >= 4:
                tier_score += 8.0 + (0.5 if (diff == "extreme" and rank >= 5) else 0.0)
            elif rank == 3:
                tier_score += 4.5
            else:
                tier_score += 1.0

        # Warm reuse bonus (strictly post-promotion eff_same_profile!)
        warm_bonus = 0.0
        if eff_same_profile and warm_loaded and not warm_asleep:
            if eff_rec.get("allow_auto_reuse", False) and slots_act < max(1, slots_tot) and diff not in ("frontier", "extreme"):
                warm_bonus += 2.5
            elif rank >= 4 and diff in ("frontier", "extreme"):
                warm_bonus += 3.0

        cb_penalty = -15.0 if t_stat.get("circuit_open") else 0.0
        tel_bonus = float(t_stat.get("utility_delta") or 0.0) * 5.0
        time_penalty = math.log1p(max(0.0, exp_time_s)) * 1.15

        total_score = tier_score + warm_bonus + tel_bonus + cb_penalty + preserve_penalty - time_penalty

        candidates.append(
            {
                "model": eff_mid,
                "base_model": mid,
                "profile": eff_profile,
                "node": node,
                "rank": rank,
                "score": round(total_score, 3),
                "exp_time_s": round(exp_time_s, 2),
                "swap_s": round(swap_s, 2),
                "warm": eff_same_profile and warm_loaded,
                # Whether a chat can move here: no queue, no failing model, and no overnight model that would have to be unloaded
                "free": not (full or t_stat.get("circuit_open") or (needs_swap and warm_rec and warm_rec.get("overnight_only"))),
                "promotion": prom_why,
                "circuit_open": bool(t_stat.get("circuit_open")),
            }
        )

    if not candidates:
        if stay:
            return stay
        fallback_m = catalog.default_model_for_node("rtx4090") or "qwen4-35b-a3b"
        warnings.append("no_eligible_live_candidate")
        return RouteDecision(
            model=fallback_m,
            base_model=fallback_m,
            profile=catalog.profile_of(fallback_m),
            node=catalog.node_of(fallback_m),
            effort=_pick_effort(catalog, fallback_m, hard_coding, req.requested_effort),
            hard_coding=hard_coding,
            reason=f"unavailable(modalities={sorted(fp.modalities)}, toks={fp.total_prompt_tokens}, footprint={fp.total_footprint_tokens})",
            ranked_candidates=[],
            warnings=warnings,
            unavailable=True,
        )

    candidates.sort(key=lambda c: (-c["score"], c["exp_time_s"], c["model"]))
    best = candidates[0]
    if stay:
        # A chat that moves loses its prompt cache, so it moves only to a stronger model that is free, or back to the 4090
        rank_now = catalog.rank_of(stay.model)
        stronger = [c for c in candidates if needs_upgrade and c["rank"] > rank_now and c["free"]]
        if stronger:
            best = stronger[0]
        elif not (offload_recovered and best["node"] == "rtx4090" and best["rank"] >= rank_now and best["free"]):
            return stay
    eff = _pick_effort(catalog, best["model"], hard_coding, req.requested_effort)
    reason_parts = [
        f"diff={diff}",
        f"node={best['node']}",
        f"warm={int(best['warm'])}",
        f"swap={best['swap_s']}s",
        f"est={best['exp_time_s']}s",
        f"toks={fp.total_prompt_tokens}",
    ]
    if explicit_kw:
        reason_parts.insert(0, f"explicit={explicit_kw}")
    if best["promotion"]:
        reason_parts.append(best["promotion"])
    return RouteDecision(
        model=best["model"],
        base_model=best["base_model"],
        profile=best["profile"],
        node=best["node"],
        effort=eff,
        hard_coding=hard_coding,
        reason=" ".join(reason_parts),
        promotion_applied=best["promotion"],
        ranked_candidates=candidates[:6],
        warnings=warnings,
    )


PUBLIC_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "max")
ACCEPTED_SOLVE_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_ACCEPTED_SOLVE_EFFORT_SET: frozenset[str] = frozenset(ACCEPTED_SOLVE_EFFORTS)
_PUBLIC_EFFORT_SET: frozenset[str] = frozenset(PUBLIC_EFFORTS)


def normalize_effort_override(value: str | None) -> str | None:
    """Validate and normalize an explicit solver reasoning_effort override (None/blank keeps preset defaults)."""
    if value is None:
        return None
    eff = str(value).strip().lower()
    if not eff:
        return None
    if eff not in _ACCEPTED_SOLVE_EFFORT_SET:
        raise ValueError(
            f"Invalid reasoning_effort: {value!r} "
            f"(expected one of {', '.join(ACCEPTED_SOLVE_EFFORTS)})"
        )
    return eff


def resolve_effort_override(*candidates: str | None) -> str | None:
    """Normalize effort candidates in precedence order, returning the first non-empty override."""
    for cand in candidates:
        eff = normalize_effort_override(cand)
        if eff is not None:
            return eff
    return None


def normalize_acp_effort(value: str | None) -> str | None:
    """Normalize an ACP reasoning_effort value to the 5-level public scale (legacy xhigh -> max)."""
    if value is None:
        return None
    eff = str(value).strip().lower()
    if eff == "xhigh":
        eff = "max"
    return eff if eff in _PUBLIC_EFFORT_SET else None


def wrap_up_effort(effort: str | None) -> str:
    """Choose reasoning effort for a final tool-less wrap-up turn."""
    eff = str(effort or "").strip().lower()
    if eff in ("max", "xhigh", "high", "medium"):
        return "low"
    return eff or "low"


def pick_effort(
    catalog: ModelCatalog,
    model_id: str,
    hard_coding: bool,
    requested_effort: str | None = None,
) -> str:
    """Single catalog-backed effort decision shared by virtual routing and gateway auto dispatch."""
    rec = catalog.get(model_id) or {}
    if rec.get("effort") is not None:
        return str(rec["effort"])
    cur = str(requested_effort or "").strip().lower()
    if cur and (not rec.get("clamp_xhigh_to_high", False) or cur in ("none", "off", "minimal", "low", "medium")):
        return map_effort_for_model(catalog, model_id, cur)
    target = str((rec.get("hard_auto_effort") if hard_coding else rec.get("default_auto_effort")) or "high")
    return map_effort_for_model(catalog, model_id, target)


_pick_effort = pick_effort


def map_effort_for_model(catalog: ModelCatalog, model_id: str, effort: str) -> str:
    """Adapt an effort string using the model's catalog `effort_map` and `supported_efforts`."""
    eff = str(effort or "").strip().lower()
    if not eff:
        return ""
    emap = catalog.effort_map_of(model_id)
    if eff in emap:
        eff = emap[eff]
    rec = catalog.get(model_id) or {}
    supported = rec.get("supported_efforts")
    if isinstance(supported, list) and supported and eff not in supported:
        if eff in ("none", "off", "minimal"):
            for cand in ("none", "minimal", "low", supported[-1]):
                if cand in supported:
                    return cand
        if eff == "max" and "xhigh" in supported and not rec.get("clamp_xhigh_to_high", False):
            return "xhigh"
        # Closest safe fallback
        for cand in ("high", "low", "none", supported[0]):
            if cand in supported:
                return cand
    return eff


# ---------------------------------------------------------------------------
# Failure Classification, Cross-Family Escalation, & Phase Topology Planner
# ---------------------------------------------------------------------------

def classify_failure_kind(
    verify_res: dict[str, Any] | None,
    *,
    cancelled: bool = False,
    infra_errors: int = 0,
    finish_reason: str = "",
    baseline_timed_out: bool = False,
    context_exceeded: bool = False,
) -> str:
    """Classify why an attempt failed using structured returncodes/flags (never raw candidate stdout)."""
    if cancelled:
        return "CANCELLED"
    if context_exceeded or str(finish_reason).lower() in ("context_exceeded", "context_length_exceeded"):
        return "CONTEXT_EXCEEDED"
    if not verify_res or not verify_res.get("ran"):
        if infra_errors > 0:
            return "TRANSPORT_ERROR"
        if str(finish_reason).lower() == "length":
            return "OUTPUT_TRUNCATED"
        return "UNVERIFIED"
    if verify_res.get("passed"):
        return "PASSED"
    rc = verify_res.get("returncode")
    out = str(verify_res.get("output") or "")
    has_py_tb = "Traceback (most recent call last):" in out
    if verify_res.get("infra_error"):
        return "INFRA_FATAL"
    if rc in (126, 127) and not has_py_tb:
        return "INFRA_FATAL"
    if rc in (-9, 137):
        return "INFRA_FATAL"
    if verify_res.get("timed_out") or rc == 124:
        return "INFRA_FATAL" if baseline_timed_out else "GENUINE_ASSERTION"
    if str(finish_reason).lower() == "length":
        return "OUTPUT_TRUNCATED"
    if infra_errors > 0 and not out.strip():
        return "TRANSPORT_ERROR"
    return "GENUINE_ASSERTION"


def classify_repro_outcome(
    verify_res: dict[str, Any] | None,
    *,
    cancelled: bool = False,
    is_existing_regression: bool = False,
    repro_filename: str | None = None,
) -> str:
    """Distinguish a genuine assertion reproducer failure from invalid tests or infra errors.

    - For NEW auditor/peer reproducers (`is_existing_regression=False`), require an explicit
      `AssertionError` or unittest/pytest `FAIL` assertion outcome (never standalone ValueError/TypeError/AttributeError
      that can be triggered by an invalid test call or invented kwarg).
    - For ALREADY-CONFIRMED regression tests (`is_existing_regression=True`), runtime errors like
      `NameError` / `TypeError` / `AttributeError` raised inside the candidate module count as real
      candidate regressions rather than silently being ignored as `INVALID_TEST`.
    """
    if cancelled:
        return "INFRA_FAILURE"
    if not verify_res or not verify_res.get("ran"):
        return "INFRA_FAILURE"
    if verify_res.get("passed"):
        return "PASSED"
    rc = verify_res.get("returncode")
    out = str(verify_res.get("output") or "")
    low = out.lower()
    if verify_res.get("timed_out") or rc in (-9, 124, 127, 137):
        return "INFRA_FAILURE"
    # Check explicit assertion/unittest/pytest failure lines BEFORE scanning message text for
    # substrings like "killed" or "FileNotFoundError:" that can appear inside an assertion message!
    has_explicit_assertion = bool(
        re.search(r"(?m)^(?:AssertionError\b|E\s+AssertionError\b|FAIL:\s+)", out)
        or ("\nAssertionError:" in out)
        or (out.strip().endswith("AssertionError"))
    )
    if has_explicit_assertion:
        return "PROVEN_ASSERTION_BUG"
    if "memoryerror" in low or re.search(r"(?m)^(?:killed|verify\s+killed)\b|\bverify\s+killed\b|\boom[ _-]?killed\b", low):
        return "INFRA_FAILURE"
    # Syntax/fixture errors in the test harness itself are always INVALID_TEST
    always_invalid_tokens = (
        "SyntaxError:",
        "IndentationError:",
        "FileNotFoundError:",
        "IsADirectoryError:",
        "PermissionError:",
        "No such file or directory",
    )
    if any(tok in out for tok in always_invalid_tokens):
        if is_existing_regression and repro_filename:
            # Only treat as candidate regression if the innermost traceback frame is NOT the test file itself
            tb_files = re.findall(r'File "([^"]+)"', out)
            if tb_files and not tb_files[-1].endswith(repro_filename):
                return "PROVEN_ASSERTION_BUG"
        return "INVALID_TEST"

    # For already-confirmed regression tests replayed on a new candidate, candidate runtime/import errors fail the candidate!
    if is_existing_regression:
        if any(
            tok in out
            for tok in (
                "AssertionError",
                "FAILED",
                "FAIL:",
                "Traceback (most recent call last):",
                "NameError:",
                "TypeError:",
                "AttributeError:",
                "ValueError:",
                "KeyError:",
                "IndexError:",
                "ZeroDivisionError:",
                "RuntimeError:",
                "ImportError:",
                "ModuleNotFoundError:",
            )
        ):
            return "PROVEN_ASSERTION_BUG"
        return "INVALID_TEST"

    # For new reproducers: reject import/name/fixture errors up front
    new_invalid_tokens = (
        "ModuleNotFoundError:",
        "ImportError:",
        "NameError:",
    )
    if any(tok in out for tok in new_invalid_tokens):
        return "INVALID_TEST"

    # Require explicit assertion failure evidence (AssertionError or unittest/pytest FAIL)
    has_assertion_evidence = (
        "AssertionError" in out
        or "FAIL:" in out
        or bool(re.search(r"\bFAILED\s*\([^)]*failures=\d+", out))
        or bool(re.search(r"(?m)^FAILED\s+\S+::", out))
    )
    if has_assertion_evidence:
        return "PROVEN_ASSERTION_BUG"
    return "INVALID_TEST"


def next_escalation_model(
    catalog: ModelCatalog,
    current_model: str,
    attempted_families: set[str],
    footprint: RequestFootprint,
    cluster: dict[str, Any],
    *,
    allow_extreme: bool = False,
    telemetry: dict[str, dict[str, Any]] | None = None,
    leases: dict[str, Any] | None = None,
    run_id: str = "",
) -> str | None:
    """Select the next higher-rank cross-family model purely from catalog capabilities,
    enforcing live swap-safety, active-slot, unknown-model, and lease invariants."""
    cur_cid = catalog.resolve_id(current_model) or current_model
    cur_rank = catalog.rank_of(cur_cid)
    cur_fam = catalog.family_of(cur_cid)
    tried = set(attempted_families)
    if cur_fam:
        tried.add(cur_fam)
    tel = telemetry or {}

    cands: list[tuple[int, int, float, str]] = []
    for mid, rec in catalog.all_models().items():
        if rec.get("kind") in ("auto", "jev") or rec.get("tier") == "decision":
            continue
        if rec.get("unknown_live"):
            continue
        if rec.get("overnight_only") and not allow_extreme:
            continue
        fam = str(rec.get("family") or "")
        rank = int(rec.get("rank") or 0)
        if not fam or fam in tried or rank <= cur_rank:
            continue
        node = str(rec.get("node") or "")
        nst = cluster.get(_node_for_cluster_key(node)) or {}
        if not nst.get("available"):
            continue
        if not rec.get("auto_selectable", False) and not (rec.get("overnight_only") and allow_extreme):
            continue
        if not footprint.modalities.issubset(catalog.modalities_of(mid)):
            continue
        eff_mid, _ = resolve_context_promotion(catalog, mid, footprint)
        eff_rec = catalog.get(eff_mid) or rec
        if eff_rec.get("overnight_only") and not allow_extreme:
            continue
        if footprint.has_tools and not eff_rec.get("supports_tools", True):
            continue
        if not footprint.modalities.issubset(catalog.modalities_of(eff_mid)):
            continue
        if footprint.total_footprint_tokens > catalog.ctx_of(eff_mid):
            continue
        if (tel.get(eff_mid) or {}).get("circuit_open"):
            continue
        # Live swap-safety, unknown-model, and lease checks (identical to select_route!)
        warm_model = nst.get("active_model")
        warm_unknown = bool(warm_model and _is_unknown_live_model(catalog, warm_model, node))
        warm_profile = "" if warm_unknown else (catalog.profile_of(warm_model) if warm_model else (nst.get("profile") or ""))
        eff_profile = str(eff_rec.get("profile") or "")
        eff_same_profile = bool(not warm_unknown and warm_model and (warm_model == eff_mid or (warm_profile and warm_profile == eff_profile)))
        slots_act = int(nst.get("slots_active") or 0)
        needs_swap = bool(warm_model and not eff_same_profile)
        if needs_swap and slots_act > 0:
            continue
        if warm_unknown:
            continue
        lease_n = _active_lease_for_node(leases, node, cluster)
        if lease_n and (lease_n.get("profile") or lease_n.get("leased")):
            same_owner = bool(run_id and lease_n.get("run_id") and lease_n.get("run_id") == run_id)
            if lease_n.get("profile") != eff_profile and not same_owner:
                continue
            if catalog.slots_of(eff_mid) == 1 and not same_owner:
                continue
        cands.append((rank, 0 if int(eff_rec.get("slots") or 1) > 1 else 1, float(eff_rec.get("cold_load_s") or 0.0), eff_mid))

    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return cands[0][3]


def pick_cross_family_auditor(
    catalog: ModelCatalog,
    lead_model: str,
    prompt_tokens: int,
    cluster: dict[str, Any],
    *,
    allow_swap: bool = True,
    max_swap_s: float = 60.0,
    require_tools: bool = True,
) -> str | None:
    """Pick the best live cross-family, cross-node auditor from catalog capabilities."""
    lead_cid = catalog.resolve_id(lead_model) or lead_model
    lead_fam = catalog.family_of(lead_cid)
    lead_node = catalog.node_of(lead_cid)
    cands: list[tuple[int, float, str]] = []
    for mid, rec in catalog.all_models().items():
        if "auditor" not in (rec.get("roles") or []):
            continue
        if rec.get("overnight_only") or rec.get("unknown_live"):
            continue
        if require_tools and not rec.get("supports_tools", True):
            continue
        if rec.get("family") == lead_fam or rec.get("node") == lead_node:
            continue
        node = str(rec.get("node") or "")
        if not is_model_eligible(
            catalog,
            mid,
            cluster,
            prompt_tokens=prompt_tokens,
            headroom_tokens=4096,
            require_tools=require_tools,
            allow_busy_3080_swap=allow_swap,
        ):
            continue
        nst = cluster.get(_node_for_cluster_key(node)) or {}
        warm_prof = str(nst.get("profile") or "")
        same_prof = bool(nst.get("loaded") and warm_prof and warm_prof == str(rec.get("profile") or ""))
        swap_s = 0.0 if same_prof else float(rec.get("cold_load_s") or 0.0)
        if not allow_swap and swap_s > 0.0:
            continue
        if swap_s > max_swap_s:
            continue
        cands.append((-int(rec.get("rank") or 0), swap_s, mid))
    if not cands:
        return None
    cands.sort()
    return cands[0][2]


def plan_phase_topology(
    catalog: ModelCatalog,
    *,
    lead_model: str,
    prompt_tokens: int,
    cluster: dict[str, Any],
    worker_pool: list[str] | None = None,
    test_board_pool: list[str] | None = None,
    auditor_model: str | None = None,
    cutoff_model: str | None = None,
    m5_max_lanes: int = 1,
    pin_3080_profile: str | None = None,
    swap_lead_node: bool = False,
) -> dict[str, Any]:
    """Enforce single-profile-per-node and joint M5/3080 slot caps across all phase pools.

    Guarantees:
    - At most ONE 3080 profile across worker_pool, test_board_pool, auditor_model, and cutoff_model.
    - Total M5 Pro slots across worker_pool + test_board_pool <= m5_max_lanes.
    - Never repopulates an empty helper pool with a 1-slot lead.
    - Every surviving model is live and fits `prompt_tokens`.

    `swap_lead_node` keeps models that share the lead's node, for a run that leases them all and swaps between them.
    """
    lead_cid = catalog.resolve_id(lead_model) or lead_model
    lead_node = catalog.node_of(lead_cid)

    def _fits_live(m: str | None) -> bool:
        may_swap = bool(swap_lead_node and m and catalog.node_of(m) == lead_node)
        return is_model_eligible(
            catalog,
            m,
            cluster,
            prompt_tokens=prompt_tokens,
            headroom_tokens=2048,
            allow_busy_3080_swap=True,
            allow_swap_active_node=may_swap,
            allow_evict_overnight=may_swap,
        )

    # Determine the single allowed 3080 profile for this phase (clear pin if offline/leased/foreign!)
    r3 = cluster.get("rtx3080") or {}
    chosen_3080_prof: str | None = pin_3080_profile
    if chosen_3080_prof:
        pin_m3 = catalog.normalize_backend_model("rtx3080", None, profile=chosen_3080_prof)
        if not (pin_m3 and _fits_live(pin_m3)):
            chosen_3080_prof = None
    if not chosen_3080_prof and auditor_model and catalog.node_of(auditor_model) == "rtx3080" and _fits_live(auditor_model):
        chosen_3080_prof = catalog.profile_of(auditor_model)
    if not chosen_3080_prof and r3.get("available"):
        # Prefer warm profile if it fits, else pick from requested pools
        for cand_list in (worker_pool or [], test_board_pool or []):
            for m in cand_list:
                if catalog.node_of(m) == "rtx3080" and _fits_live(m):
                    chosen_3080_prof = catalog.profile_of(m)
                    break
            if chosen_3080_prof:
                break

    def _filter_list(items: list[str] | None, *, m5_budget: int, r3_budget: int) -> tuple[list[str], int, int]:
        out: list[str] = []
        m5_used = 0
        r3_used = 0
        for m in items or []:
            if not _fits_live(m):
                continue
            cid = catalog.resolve_id(m) or m
            node = catalog.node_of(cid)
            if node == "m5_pro":
                if m5_used >= m5_budget:
                    continue
                m5_used += 1
            elif node == "rtx3080":
                prof = catalog.profile_of(cid)
                if chosen_3080_prof and prof != chosen_3080_prof:
                    continue
                if r3_used >= r3_budget:
                    continue
                r3_used += 1
            out.append(cid)
        return out, m5_used, r3_used

    r3_cap = 0
    if chosen_3080_prof:
        m3 = catalog.normalize_backend_model("rtx3080", None, profile=chosen_3080_prof)
        r3_cap = catalog.slots_of(m3) if m3 else 1

    eff_auditor = None
    if auditor_model and _fits_live(auditor_model):
        a_cid = catalog.resolve_id(auditor_model) or auditor_model
        if catalog.node_of(a_cid) != "rtx3080" or not chosen_3080_prof or catalog.profile_of(a_cid) == chosen_3080_prof:
            eff_auditor = a_cid

    eff_workers, m5_w, r3_w = _filter_list(worker_pool, m5_budget=max(0, m5_max_lanes), r3_budget=r3_cap)
    eff_testers, m5_t, r3_t = _filter_list(
        test_board_pool,
        m5_budget=max(0, m5_max_lanes - m5_w),
        r3_budget=max(0, r3_cap - r3_w),
    )

    # Pick a no-swap cutoff_model that never conflicts with chosen_3080_prof or 1-slot lead
    eff_cutoff = None
    if cutoff_model and _fits_live(cutoff_model):
        c_cid = catalog.resolve_id(cutoff_model) or cutoff_model
        if catalog.node_of(c_cid) == "rtx3080" and chosen_3080_prof and catalog.profile_of(c_cid) != chosen_3080_prof:
            c_cid = None
        if c_cid and catalog.node_of(c_cid) == lead_node and catalog.slots_of(lead_cid) == 1:
            c_cid = None
        eff_cutoff = c_cid
    if not eff_cutoff:
        m5_def = catalog.default_model_for_node("m5_pro")
        if m5_def and _fits_live(m5_def):
            eff_cutoff = m5_def
        elif chosen_3080_prof:
            m3 = catalog.normalize_backend_model("rtx3080", None, profile=chosen_3080_prof)
            if m3 and _fits_live(m3):
                eff_cutoff = m3
        if not eff_cutoff:
            eff_cutoff = lead_cid

    # Never report a 3080 profile to lease when zero 3080 models survived across all pools/roles!
    uses_3080 = any(
        m and catalog.node_of(m) == "rtx3080"
        for m in list(eff_workers) + list(eff_testers) + [eff_auditor, eff_cutoff]
    )
    if not uses_3080:
        chosen_3080_prof = None

    return {
        "lead_model": lead_cid,
        "worker_pool": eff_workers,
        "test_board_pool": eff_testers,
        "auditor_model": eff_auditor,
        "cutoff_model": eff_cutoff,
        "rtx3080_profile": chosen_3080_prof,
        "m5_lanes_used": m5_w + m5_t,
        "rtx3080_slots_used": r3_w + r3_t,
    }


def expand_parametric_pool(
    pool_spec: list[Any] | None,
    catalog: ModelCatalog,
    cluster: dict[str, Any] | None = None,
) -> list[str]:
    """Expand concise parametric pool specs into concrete model lists.

    Supports:
    - Plain model strings: `"qwen4-m5-pro"`
    - Count specs: `{"model": "qwen4-35b-a3b-swarm-32k", "count": "slots"}` or `{"model": ..., "count": 4}`
    - Role/node selector specs: `{"node": "rtx4090", "tier": "mid", "min_ctx": 65536, "count": "slots"}`
    """
    out: list[str] = []
    for item in pool_spec or []:
        if isinstance(item, str):
            out.append(item)
            continue
        if not isinstance(item, dict):
            continue
        model_id = item.get("model")
        if not model_id:
            # Query catalog by node / tier / role / min_ctx
            want_node = item.get("node")
            want_tier = item.get("tier")
            want_role = item.get("role")
            min_ctx = int(item.get("min_ctx") or 0)
            for mid, rec in catalog.all_models().items():
                if want_node and rec.get("node") != want_node:
                    continue
                if want_tier and rec.get("tier") != want_tier:
                    continue
                if want_role and want_role not in (rec.get("roles") or []):
                    continue
                if min_ctx and int(rec.get("ctx") or 0) < min_ctx:
                    continue
                model_id = mid
                break
        if not model_id:
            continue
        raw_cnt = item.get("count", 1)
        if str(raw_cnt).lower() in ("slots", "auto"):
            node = catalog.node_of(str(model_id))
            live_slots = int(((cluster or {}).get(_node_for_cluster_key(node)) or {}).get("slots_total") or 0)
            cnt = live_slots if live_slots > 0 else catalog.slots_of(str(model_id))
            cap = int(item.get("max_count") or 0)
            if cap > 0:
                cnt = min(cnt, cap)
        else:
            cnt = max(0, int(raw_cnt))
        out.extend([str(model_id)] * cnt)
    return out
