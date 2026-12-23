"""How often the same check has failed since it last passed. A model that cannot get a test to pass may need a stronger one."""
from collections import defaultdict
from itertools import takewhile
import json
import re

from chats import text_of

FROM_FOLDER = re.compile(r"^\s*cd\s+(\"[^\"]*\"|'[^']*'|\S+)\s*(&&|;)\s*")
SHORTENED = re.compile(r"\s*(2>&1)?\s*\|\s*(tail|head)\b[^|;&]*$")
EXIT_CODE = re.compile(r"\bexit(?:ed with)?(?: code)?:? (-?\d+)\b", re.I)
SAYS_FAILED = re.compile(
    r"\b[1-9]\d* (failed|failures?|errors?)\b|^(FAILED|--- FAIL:)|^Traceback \(most recent call last\)"
    r"|\berror(\[\w+\]| \w+)?: |^npm (error|ERR!)", re.M)


def _json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _check(call):
    """(command without the parts that only change where it runs or how much it shows, whether its exit code is hidden)"""
    function = call.get("function")
    arguments = function.get("arguments") if isinstance(function, dict) else None
    arguments = _json(arguments) if isinstance(arguments, str) else arguments
    command = (arguments.get("command") or arguments.get("cmd")) if isinstance(arguments, dict) else None
    if isinstance(command, list):
        command = " ".join(map(str, command))
    if not isinstance(command, str):
        return None
    whole = FROM_FOLDER.sub("", command)
    check = SHORTENED.sub("", whole)
    return " ".join(check.split()), check != whole


def _failed(output, hidden_exit_code):
    result = _json(output)
    if isinstance(result, dict) and isinstance(result.get("exit_code"), int):
        code, output = result["exit_code"], str(result.get("output") or "")
    else:
        found = EXIT_CODE.search(output)
        code = int(found[1]) if found else None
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
            if isinstance(call, dict) and (check := _check(call)):
                checks[str(call.get("id"))] = check
        if message.get("role") == "tool" and (check := checks.get(str(message.get("tool_call_id")))):
            command, hidden = check
            outputs[command].append((message.get("content"), hidden))
    return max((_failures_at_the_end(ran) for ran in outputs.values() if len(ran) >= runs), default=0)


def _failures_at_the_end(ran):
    return sum(1 for _ in takewhile(lambda run: _failed(text_of(run[0]), run[1]), reversed(ran)))
