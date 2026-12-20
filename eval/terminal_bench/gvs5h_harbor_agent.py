"""Harbor BaseAgent adapter running the 4-machine GVS5H multi-agent pipeline on Terminal-Bench 4.1.

Runs directly against a live Harbor container via `environment.exec(...)`:
1. Container recon + GVS5H planning & ideation on the primary 4090 model (`mistral5-nano`, `xhigh`).
2. Parallel 5-peer 32K adversarial verification swarm (`4x qwen4-3080-swarm` + `1x qwen4-m5-pro`,
   PS5 `jev-decision` coached) producing non-destructive verification checks concurrently with Round 1.
3. Round 1 Lead Coder executing `run_command`, `read_file`, `write_file`, and `edit_file` directly
   inside the Harbor container with unlimited advancing turns (4-round stall detection + 80-turn cap)
   and stable `x-session-id` headers for Basalt KV prefix caching.
4. Post-Round-1 peer check execution + optional fresh-context White-Box Adversarial Auditor
   (for dual-slot `gvs5h-nano-2x-audit`) + targeted Round 2 Fixer when any real gap is proven.

Usage with Harbor CLI:
    harbor run -p ~/p2p/tb41/terminal-bench/<task> \\
      --agent-import-path gvs5h_harbor_agent:Gvs5hHarborAgent \\
      --agent-kwarg preset=gvs5h-nano-swarm32k \\
      --env docker -n 1
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

def _load_gateway_key() -> str:
    env_key = os.environ.get("GVS5H_GATEWAY_KEY", os.environ.get("ESCALATION_GATEWAY_KEY", "")).strip()
    if env_key:
        return env_key
    key_file = Path(
        os.environ.get(
            "GVS5H_GATEWAY_KEY_FILE",
            os.environ.get("ESCALATION_GATEWAY_KEY_FILE", "~/.config/opencode/home-gateway.key"),
        )
    ).expanduser()
    try:
        if key_file.exists():
            txt = key_file.read_text(encoding="utf-8").strip()
            if txt:
                return txt
    except Exception:
        pass
    return "local"


DEFAULT_GATEWAY_BASE = os.environ.get("GVS5H_GATEWAY_BASE", "http://127.0.0.1:8090/v1").rstrip("/")
DEFAULT_GATEWAY_KEY = _load_gateway_key()
DEFAULT_SAFETY_CAP = int(os.environ.get("GVS5H_TB_SAFETY_CAP", "80"))
DEFAULT_STALL_ROUNDS = int(os.environ.get("GVS5H_TB_STALL_ROUNDS", "4"))

CONTAINER_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Execute a bash command inside the task container and return return_code, stdout, and stderr. "
                "Prefer concise, targeted commands and inspect only relevant output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run inside the container."},
                    "cwd": {"type": "string", "description": "Optional working directory inside the container."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 180, max 600)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a bounded line range from a UTF-8 text file inside the container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path inside the container."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 249)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full UTF-8 content to a file inside the container (creates parent dirs automatically).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path inside the container."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target substring inside an existing container file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside the container."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]

READONLY_AUDITOR_TOOL_SPECS: list[dict[str, Any]] = [
    CONTAINER_TOOL_SPECS[0],  # run_command (instructed read-only / non-destructive)
    CONTAINER_TOOL_SPECS[1],  # read_file
]

PEER_SLICES: list[tuple[str, str]] = [
    ("acceptance_criteria", "Check every explicit functional requirement, CLI/API contract, and expected output artifact."),
    ("boundaries_edge_cases", "Check empty/null/extreme inputs, numeric precision, error handling, and boundary conditions."),
    ("paths_formats_perms", "Check exact file paths, filenames, schemas/JSON/CSV formatting, exit codes, and permissions."),
    ("regression_side_effects", "Check that existing functionality/files were not broken and no stray temp artifacts remain."),
    ("integration_idempotency", "Check end-to-end integration flows, determinism/re-runnability, and performance/timeout budgets."),
]

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "gvs5h-nano-swarm32k": {
        "lead_model": "mistral5-nano",
        "lead_effort": "xhigh",
        "lead_max_tokens": 32768,
        "peer_pool": [
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-m5-pro",
        ],
        "peer_effort": "medium",
        "peer_max_tokens": 6144,
        "auditor_model": None,
        "auditor_effort": "high",
        "decision_model": "jev-decision",
    },
    "gvs5h-nano-audit": {
        "lead_model": "mistral5-nano",
        "lead_effort": "xhigh",
        "lead_max_tokens": 32768,
        "peer_pool": [
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-3080-swarm",
            "qwen4-m5-pro",
        ],
        "peer_effort": "medium",
        "peer_max_tokens": 6144,
        "auditor_model": "mistral5-nano",
        "auditor_effort": "high",
        "decision_model": "jev-decision",
    },
}


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _truncate(text: str, limit: int = 8000) -> str:
    s = text or ""
    if len(s) <= limit:
        return s
    head = limit // 2
    tail = limit - head - 60
    return f"{s[:head]}\n... [truncated {len(s) - limit} chars] ...\n{s[-tail:]}"


def _chat_completion(
    *,
    gateway_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.2,
    session_id: str | None = None,
    flow_id: str | None = None,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """OpenAI-compatible chat completion call (non-streaming, with retries on transient 5xx)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if session_id:
        headers["x-session-id"] = session_id
    if flow_id:
        headers["x-llm-flow-id"] = flow_id

    data = json.dumps(payload).encode("utf-8")
    url = f"{gateway_base}/chat/completions"
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = raw.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason") or "stop",
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                raise RuntimeError(f"Gateway HTTP {exc.code} for {model}: {body}") from exc
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(f"Gateway call failed for {model} after retries: {last_err}")


def _extract_code_block(text: str) -> str:
    cleaned = _strip_think(text)
    m = re.search(r"```(?:bash|sh|python|py)?\s*\n(.*?)```", cleaned, flags=re.S)
    return m.group(1).strip() if m else ""


class Gvs5hHarborAgent(BaseAgent):
    """Harbor BaseAgent adapter for the 4-machine GVS5H local swarm."""

    @staticmethod
    def name() -> str:
        return "gvs5h-local"

    def version(self) -> str | None:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        preset: str = "gvs5h-nano-swarm32k",
        gateway_base: str | None = None,
        gateway_key: str | None = None,
        lead_model: str | None = None,
        auditor_model: str | None = None,
        enable_peers: bool = True,
        max_rounds: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.preset = preset if preset in PRESET_DEFAULTS else "gvs5h-nano-swarm32k"
        cfg = dict(PRESET_DEFAULTS[self.preset])
        if lead_model:
            cfg["lead_model"] = lead_model
        elif model_name and "/" not in model_name:
            cfg["lead_model"] = model_name
        if auditor_model is not None:
            cfg["auditor_model"] = auditor_model or None
        self.cfg = cfg
        self.gateway_base = (gateway_base or DEFAULT_GATEWAY_BASE).rstrip("/")
        self.gateway_key = gateway_key or DEFAULT_GATEWAY_KEY
        self.enable_peers = bool(enable_peers)
        self.max_rounds = int(max_rounds)

    async def setup(self, environment: BaseEnvironment) -> None:
        # Container already has its full task environment; nothing to install inside container.
        return None

    async def _exec(
        self,
        environment: BaseEnvironment,
        command: str,
        *,
        cwd: str | None = None,
        timeout_sec: int = 180,
    ) -> ExecResult:
        return await environment.exec(
            command=command,
            cwd=cwd,
            timeout_sec=max(5, min(600, int(timeout_sec))),
        )

    async def _tool_dispatch(
        self,
        environment: BaseEnvironment,
        name: str,
        args: dict[str, Any],
        *,
        readonly: bool = False,
    ) -> tuple[str, bool]:
        """Execute one tool call inside the container. Returns (json_output, mutated)."""
        if name == "run_command":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return json.dumps({"error": "command is required"}), False
            cwd = args.get("cwd")
            timeout = int(args.get("timeout") or 180)
            res = await self._exec(environment, cmd, cwd=cwd, timeout_sec=timeout)
            return json.dumps(
                {
                    "return_code": res.return_code,
                    "stdout": _truncate(res.stdout or "", 7000),
                    "stderr": _truncate(res.stderr or "", 3000),
                }
            ), (not readonly)

        if name == "read_file":
            path = str(args.get("path") or "").strip()
            if not path:
                return json.dumps({"error": "path is required"}), False
            start_line = max(1, int(args.get("start_line") or 1))
            end_line = int(args.get("end_line") or (start_line + 249))
            end_line = max(start_line, min(end_line, start_line + 499))
            payload = base64.b64encode(json.dumps({"path": path, "s": start_line, "e": end_line}).encode()).decode()
            safe_cmd = (
                "python3 -c \"import base64,json;from pathlib import Path;"
                f"d=json.loads(base64.b64decode('{payload}').decode());p=Path(d['path']);"
                "lines=p.read_text(encoding='utf-8',errors='replace').splitlines() if p.exists() else None;"
                "print(json.dumps({'error':f'Not found: {p}'}) if lines is None else "
                "json.dumps({'path':str(p),'total_lines':len(lines),'start':d['s'],'end':min(d['e'],len(lines)),"
                "'text':'\\n'.join(f'{i}: {lines[i-1]}' for i in range(d['s'],min(d['e'],len(lines))+1))}))\""
            )
            res = await self._exec(environment, safe_cmd, timeout_sec=30)
            out = (res.stdout or "").strip() or json.dumps({"error": (res.stderr or "read_file failed")[:500]})
            return _truncate(out, 12000), False

        if name == "write_file":
            if readonly:
                return json.dumps({"error": "write_file is disabled in read-only audit mode"}), False
            path = str(args.get("path") or "").strip()
            content = str(args.get("content") or "")
            if not path:
                return json.dumps({"error": "path is required"}), False
            payload = base64.b64encode(json.dumps({"path": path, "content": content}).encode()).decode()
            safe_cmd = (
                "python3 -c \"import base64,json;from pathlib import Path;"
                f"d=json.loads(base64.b64decode('{payload}').decode());p=Path(d['path']);"
                "p.parent.mkdir(parents=True,exist_ok=True);p.write_text(d['content'],encoding='utf-8');"
                "print(json.dumps({'ok':True,'path':str(p),'bytes':len(d['content'].encode('utf-8'))}))\""
            )
            res = await self._exec(environment, safe_cmd, timeout_sec=30)
            out = (res.stdout or "").strip() or json.dumps({"error": (res.stderr or "write_file failed")[:500]})
            return out, True

        if name == "edit_file":
            if readonly:
                return json.dumps({"error": "edit_file is disabled in read-only audit mode"}), False
            path = str(args.get("path") or "").strip()
            target = str(args.get("target") or "")
            replacement = str(args.get("replacement") or "")
            if not path or not target:
                return json.dumps({"error": "path and target are required"}), False
            payload = base64.b64encode(
                json.dumps({"path": path, "target": target, "replacement": replacement}).encode()
            ).decode()
            safe_cmd = (
                "python3 -c \"import base64,json;from pathlib import Path;"
                f"d=json.loads(base64.b64decode('{payload}').decode());p=Path(d['path']);\n"
                "if not p.exists(): print(json.dumps({'error':f'Not found: {p}'}))\n"
                "else:\n"
                " s=p.read_text(encoding='utf-8',errors='replace')\n"
                " c=s.count(d['target'])\n"
                " if c==0: print(json.dumps({'error':'target text not found'}))\n"
                " else:\n"
                "  p.write_text(s.replace(d['target'],d['replacement']),encoding='utf-8')\n"
                "  print(json.dumps({'ok':True,'path':str(p),'replacements':c}))\""
            )
            res = await self._exec(environment, safe_cmd, timeout_sec=30)
            out = (res.stdout or "").strip() or json.dumps({"error": (res.stderr or "edit_file failed")[:500]})
            return out, True

        return json.dumps({"error": f"Unknown tool: {name}"}), False

    async def _run_tool_loop(
        self,
        *,
        environment: BaseEnvironment,
        role: str,
        model: str,
        effort: str,
        max_tokens: int,
        system_prompt: str,
        user_prompt: str,
        session_id: str,
        readonly: bool,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
    ) -> str:
        specs = READONLY_AUDITOR_TOOL_SPECS if readonly else CONTAINER_TOOL_SPECS
        rounds_cap = max(8, DEFAULT_SAFETY_CAP) if self.max_rounds <= 0 else max(1, self.max_rounds)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        recent_sigs: list[str] = []
        last_answer = ""
        for step in range(1, rounds_cap + 1):
            t0 = time.monotonic()
            resp = await asyncio.to_thread(
                _chat_completion,
                gateway_base=self.gateway_base,
                api_key=self.gateway_key,
                model=model,
                messages=msgs,
                tools=specs,
                reasoning_effort=effort,
                max_tokens=max_tokens,
                temperature=0.2,
                session_id=session_id,
                flow_id=f"tb41:{role}:r{step}",
            )
            dt = round(time.monotonic() - t0, 2)
            totals["prompt_tokens"] += resp["prompt_tokens"]
            totals["completion_tokens"] += resp["completion_tokens"]
            tcs = list(resp.get("tool_calls") or [])
            content = _strip_think(resp.get("content") or "")
            trace.append(
                {
                    "role": role,
                    "step": step,
                    "model": model,
                    "elapsed_s": dt,
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "tool_calls": [((tc.get("function") or {}).get("name") or "?") for tc in tcs],
                    "finish_reason": resp.get("finish_reason"),
                }
            )
            amsg: dict[str, Any] = {"role": "assistant", "content": content}
            if tcs:
                amsg["tool_calls"] = tcs
            msgs.append(amsg)
            if not tcs:
                last_answer = content
                break

            step_sig_parts: list[str] = []
            for tc in tcs:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                step_sig_parts.append(f"{tname}:{json.dumps(parsed_args, sort_keys=True)[:240]}")
                tool_out, _ = await self._tool_dispatch(environment, tname, parsed_args, readonly=readonly)
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{step}_{tname}",
                        "name": tname,
                        "content": tool_out,
                    }
                )

            sig = "|".join(step_sig_parts)
            recent_sigs.append(sig)
            if len(recent_sigs) >= DEFAULT_STALL_ROUNDS and len(set(recent_sigs[-DEFAULT_STALL_ROUNDS:])) == 1:
                msgs.append(
                    {
                        "role": "user",
                        "content": "You repeated the exact same tool call 4 times in a row. Stop repeating and either change approach or summarize your final verified state.",
                    }
                )
                break
        return last_answer

    def _run_peer_check_generator(
        self,
        *,
        idx: int,
        model: str,
        instruction: str,
        recon: str,
        plan: str,
        session_prefix: str,
    ) -> dict[str, Any]:
        slice_name, slice_guide = PEER_SLICES[idx % len(PEER_SLICES)]
        sys_p = (
            f"You are adversarial verification peer `{slice_name}` on a parallel GVS5H verification board. "
            f"{slice_guide}\n"
            "Write ONE concise, strictly NON-DESTRUCTIVE bash verification script inside a ```bash ... ``` block "
            "that checks whether the container satisfies the task instruction for your slice (exiting 0 on PASS, "
            "non-zero with a concise diagnostic on FAIL). NEVER modify or delete task files, NEVER guess behavior "
            "not explicitly required by the instruction, and keep runtime under 30 seconds."
        )
        usr_p = (
            f"TASK INSTRUCTION:\n{instruction[:12000]}\n\n"
            f"CONTAINER RECON:\n{recon[:3000]}\n\n"
            f"LEAD PLAN:\n{plan[:3000]}\n\n"
            f"Emit ONLY a concise non-destructive verification script for slice `{slice_name}` in a ```bash``` block."
        )
        t0 = time.monotonic()
        try:
            resp = _chat_completion(
                gateway_base=self.gateway_base,
                api_key=self.gateway_key,
                model=model,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                reasoning_effort=self.cfg["peer_effort"],
                max_tokens=int(self.cfg["peer_max_tokens"]),
                temperature=0.3,
                session_id=f"{session_prefix}-peer-{idx + 1}",
                flow_id=f"tb41:peer:{slice_name}",
                timeout_s=240,
            )
            script = _extract_code_block(resp.get("content") or "")
            return {
                "slice": slice_name,
                "model": model,
                "script": script,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "slice": slice_name,
                "model": model,
                "script": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": str(exc)[:200],
            }

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        t_start = time.monotonic()
        sid = f"gvs5h-tb41-{(self.session_id or 'trial')[:36]}"
        trace: list[dict[str, Any]] = []
        totals = {"prompt_tokens": 0, "completion_tokens": 0}
        lead_model = self.cfg["lead_model"]
        lead_effort = self.cfg["lead_effort"]
        lead_max_tokens = int(self.cfg["lead_max_tokens"])

        # 0. Quick read-only container recon
        recon_res = await self._exec(
            environment,
            "pwd && ls -la && (find . -maxdepth 2 -not -path '*/.*' 2>/dev/null | head -n 60) && "
            "uname -a && (which python3 gcc g++ cargo rustc go node bun jq git 2>/dev/null || true)",
            timeout_sec=30,
        )
        recon_txt = _truncate((recon_res.stdout or "") + "\n" + (recon_res.stderr or ""), 4000)

        # 1. GVS5H Plan + Ideation on 4090 lead
        plan_resp = await asyncio.to_thread(
            _chat_completion,
            gateway_base=self.gateway_base,
            api_key=self.gateway_key,
            model=lead_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the GVS5H Lead Architect solving a Terminal-Bench 4.1 task inside a Linux container. "
                        "Produce a crisp engineering plan: (1) exact deliverables/paths/formats required, "
                        "(2) step-by-step execution strategy, and (3) top 5 edge cases or verification traps."
                    ),
                },
                {
                    "role": "user",
                    "content": f"TASK INSTRUCTION:\n{instruction}\n\nCONTAINER RECON:\n{recon_txt}",
                },
            ],
            reasoning_effort="high",
            max_tokens=4096,
            temperature=0.2,
            session_id=f"{sid}-plan",
            flow_id="tb41:plan",
        )
        plan_txt = _strip_think(plan_resp.get("content") or "")
        totals["prompt_tokens"] += plan_resp["prompt_tokens"]
        totals["completion_tokens"] += plan_resp["completion_tokens"]
        trace.append({"role": "plan", "model": lead_model, "elapsed_s": round(time.monotonic() - t_start, 2)})

        # 2. Launch parallel 5-peer 32K adversarial verification swarm concurrently with Round 1
        peer_pool = list(self.cfg.get("peer_pool") or []) if self.enable_peers else []
        peer_executor = ThreadPoolExecutor(max_workers=max(1, len(peer_pool))) if peer_pool else None
        peer_futures = (
            [
                peer_executor.submit(
                    self._run_peer_check_generator,
                    idx=i,
                    model=m,
                    instruction=instruction,
                    recon=recon_txt,
                    plan=plan_txt,
                    session_prefix=sid,
                )
                for i, m in enumerate(peer_pool)
            ]
            if peer_executor
            else []
        )

        # 3. Round 1 Lead Coder directly inside live Harbor container
        r1_sys = (
            "You are the GVS5H Lead Engineer working directly inside a live Linux container to solve a Terminal-Bench 4.1 task. "
            "You have `run_command`, `read_file`, `write_file`, and `edit_file`.\n"
            "- Read existing files and requirements carefully before making changes.\n"
            "- Build, run, and thoroughly self-test every deliverable and edge case inside the container.\n"
            "- Clean up any temporary scratch files you created before finishing.\n"
            "- When completely verified, stop calling tools and give a concise factual summary of what you built and verified."
        )
        r1_user = (
            f"TASK INSTRUCTION:\n{instruction}\n\n"
            f"CONTAINER RECON:\n{recon_txt}\n\n"
            f"ARCHITECTURE PLAN & TRAPS:\n{plan_txt[:4000]}\n\n"
            "Implement and thoroughly verify the complete solution inside the container."
        )
        r1_summary = await self._run_tool_loop(
            environment=environment,
            role="lead_r1",
            model=lead_model,
            effort=lead_effort,
            max_tokens=lead_max_tokens,
            system_prompt=r1_sys,
            user_prompt=r1_user,
            session_id=f"{sid}-lead-r1",
            readonly=False,
            trace=trace,
            totals=totals,
        )

        # 4. Harvest parallel peer verification checks & run them non-destructively inside container
        peer_failures: list[str] = []
        peer_passed = 0
        peer_total = 0
        if peer_executor is not None:
            try:
                for fut in peer_futures:
                    try:
                        pr = fut.result(timeout=20)
                    except Exception:
                        continue
                    totals["prompt_tokens"] += pr.get("prompt_tokens", 0)
                    totals["completion_tokens"] += pr.get("completion_tokens", 0)
                    script = (pr.get("script") or "").strip()
                    if not script:
                        continue
                    peer_total += 1
                    b64_sc = base64.b64encode(script.encode("utf-8")).decode("ascii")
                    chk_path = f"/tmp/_gvs5h_peer_{peer_total}_{pr['slice']}.sh"
                    chk_cmd = (
                        f"python3 -c \"import base64;open('{chk_path}','wb').write(base64.b64decode('{b64_sc}'))\" && "
                        f"bash '{chk_path}'"
                    )
                    chk_res = await self._exec(environment, chk_cmd, timeout_sec=60)
                    if chk_res.return_code == 0:
                        peer_passed += 1
                    else:
                        detail = _truncate((chk_res.stdout or "") + "\n" + (chk_res.stderr or ""), 1200)
                        peer_failures.append(
                            f"- FAILED `{pr['slice']}` ({pr['model']}, rc={chk_res.return_code}, script at `{chk_path}`):\n{detail}"
                        )
            finally:
                peer_executor.shutdown(wait=False, cancel_futures=True)

        # 5. Optional fresh-context White-Box Adversarial Auditor (e.g. dual-slot Nano)
        auditor_model = self.cfg.get("auditor_model")
        auditor_notes = ""
        auditor_found_bug = False
        if auditor_model:
            aud_sys = (
                "You are an independent WHITE-BOX ADVERSARIAL AUDITOR inspecting a container after Round 1 completion. "
                "Do NOT modify workspace deliverables; use read-only commands and `read_file` to verify EVERY requirement, "
                "output file, format, edge case, and any failing peer check against the EXACT task instruction. "
                "Ignore buggy/over-strict peer checks that contradict the instruction. "
                "End with `VERDICT: ALL_CLEAR` if every requirement is 100% met, or `VERDICT: NEEDS_FIX` followed by exact proven bugs."
            )
            aud_user = (
                f"TASK INSTRUCTION:\n{instruction}\n\n"
                f"ROUND 1 SUMMARY:\n{r1_summary[:2500]}\n\n"
                f"PEER VERIFICATION ({peer_passed}/{peer_total} passed):\n"
                + ("\n".join(peer_failures) if peer_failures else "All peer checks passed.")
            )
            auditor_notes = await self._run_tool_loop(
                environment=environment,
                role="whitebox_auditor",
                model=str(auditor_model),
                effort=str(self.cfg.get("auditor_effort") or "high"),
                max_tokens=16384,
                system_prompt=aud_sys,
                user_prompt=aud_user,
                session_id=f"{sid}-auditor",
                readonly=True,
                trace=trace,
                totals=totals,
            )
            auditor_found_bug = "VERDICT: ALL_CLEAR" not in auditor_notes.upper()

        # 6. Round 2 Fixer if any peer check failed or white-box auditor flagged real issues
        ran_r2 = False
        if peer_failures or auditor_found_bug:
            ran_r2 = True
            r2_sys = (
                "You are the GVS5H Round 2 Audit & Fix Engineer working directly inside the live container. "
                "Inspect each reported failure carefully against the EXACT task instruction. "
                "Fix every real bug or spec mismatch cleanly, ignore any buggy peer check that contradicts the instruction, "
                "and re-verify every requirement before finishing."
            )
            r2_user = (
                f"TASK INSTRUCTION:\n{instruction}\n\n"
                f"ROUND 1 SUMMARY:\n{r1_summary[:2000]}\n\n"
                f"PEER CHECK FAILURES ({peer_passed}/{peer_total} passed):\n"
                + ("\n".join(peer_failures) if peer_failures else "(none)")
                + (f"\n\nWHITE-BOX AUDITOR NOTES:\n{auditor_notes[:3500]}" if auditor_notes else "")
                + "\n\nAudit these findings against the exact instruction, fix every genuine issue in place, and verify."
            )
            await self._run_tool_loop(
                environment=environment,
                role="lead_r2",
                model=lead_model,
                effort=lead_effort,
                max_tokens=lead_max_tokens,
                system_prompt=r2_sys,
                user_prompt=r2_user,
                session_id=f"{sid}-lead-r2",
                readonly=False,
                trace=trace,
                totals=totals,
            )

        # Clean up our temp peer scripts inside /tmp
        await self._exec(environment, "rm -f /tmp/_gvs5h_peer_*.sh", timeout_sec=15)

        elapsed_s = round(time.monotonic() - t_start, 2)
        context.n_input_tokens = totals["prompt_tokens"]
        context.n_output_tokens = totals["completion_tokens"]
        context.metadata = {
            "preset": self.preset,
            "lead_model": lead_model,
            "auditor_model": auditor_model,
            "peer_passed": peer_passed,
            "peer_total": peer_total,
            "ran_round2": ran_r2,
            "elapsed_s": elapsed_s,
            "steps": len(trace),
        }
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "gvs5h_trace.json").write_text(
                json.dumps({"metadata": context.metadata, "trace": trace}, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
