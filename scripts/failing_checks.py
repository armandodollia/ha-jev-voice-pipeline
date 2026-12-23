"""How often the same check has failed since it last passed. A model that cannot get a test to pass may need a stronger one."""
from collections import defaultdict
from itertools import takewhile
import json
import re
import shlex

from chats import text_of

SHOWS_A_PART = re.compile(
    r"(tail|head)( +([-+]\d+|-[qv]*[nc] *[-+]?\d+\w*|-[qv]+|--(lines|bytes)[= ] *[-+]?\d+\w*|--(quiet|silent|verbose)))*")
EXIT_CODE = re.compile(r"^(?:(?:command|process) )?exit(?:ed with)? (?:code|status):? (-?\d{1,9})\b", re.I | re.M)
SAYS_FAILED = re.compile(
    r"\b[1-9]\d* (failed|failures?|errors?)\b|^(FAILED|--- FAIL:)|^Traceback \(most recent call last\)"
    r"|\berror(\[\w+\]| \w+)?: |^npm (error|ERR!)", re.M)


def _json(text):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _check(call):
    """(what tells this command from others, whether its exit code is hidden), or nothing for a call that runs no command.
    How much of the output it shows makes no difference. Everything else does, also spaces, because they can matter."""
    function = call.get("function")
    arguments = function.get("arguments") if isinstance(function, dict) else None
    arguments = _json(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(arguments, dict):
        return None
    command = arguments.get("command") or arguments.get("cmd")
    if isinstance(command, list):
        command = shlex.join(map(str, command))
    if not isinstance(command, str):
        return None
    run, pipe, last = command.rpartition("|")
    hidden = bool(pipe) and not run.endswith("|") and SHOWS_A_PART.fullmatch(last.strip()) is not None
    run = (run.rstrip().removesuffix("2>&1") if hidden else command).strip()
    return run and ((run, str(arguments.get("workdir") or arguments.get("cwd") or "")), hidden)


def _failed(output, hidden_exit_code):
    result = _json(output)
    code = None
    if isinstance(result, dict):
        code = result.get("exit_code")
        output = str(result["output"] or "") if "output" in result else output
    if type(code) is not int:                # False is no exit code
        codes = EXIT_CODE.findall(output)
        code = int(codes[-1]) if codes else None
    if code or (code == 0 and not hidden_exit_code):
        return bool(code)
    return bool(SAYS_FAILED.search(output))


def most(messages, runs=1):
    """The highest number of failures of one check since it last passed. Checks with fewer `runs` are not looked at, because
    reading every output of a long job takes time."""
    checks, outputs = {}, defaultdict(list)
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        for call in calls if isinstance(calls, list) else []:
            if isinstance(call, dict) and call.get("id") and (check := _check(call)):
                checks[str(call["id"])] = check
        if message.get("role") == "tool" and (check := checks.get(str(message.get("tool_call_id")))):
            command, hidden = check
            outputs[command].append((message.get("content"), hidden))
    return max((_failures_at_the_end(ran) for ran in outputs.values() if len(ran) >= runs), default=0)


def _failures_at_the_end(ran):
    return sum(1 for _ in takewhile(lambda run: _failed(text_of(run[0]), run[1]), reversed(ran)))
