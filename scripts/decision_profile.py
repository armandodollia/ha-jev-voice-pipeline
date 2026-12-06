"""Apply the tested voice-decision profile on the 3080's dedicated decision route."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

DECISION = "/v1/decision"
MODELS = "/v1/models"
VOICE_FIELDS = {"action", "brightness", "color", "device", "kind", "room", "scope", "step", "temperature"}
MAX_BODY_BYTES = 2_000_000

ACTION_GUIDANCE = (
    "Classify the entire utterance. 'other' is mandatory for a command to do later, a time or condition, an "
    'instruction to keep the existing state, a canceled command, a question about state, or two separate '
    "actions. A direct command must be the user's final request. Examples: 'will you lower the loft blind at "
    "sunset' -> other; 'keep the entry secured' -> other; 'close the porch shade then dim the floor lamp' -> "
    "other; 'lower the studio blind. Sorry, raise it' -> open; 'make the desk lamp warmer' -> warmer; 'turn off"
    " the kitchen lights now' -> turn_off. A command followed by a cancellation such as 'scratch that' or "
    "'never mind' is other. Leaving or keeping a device in its present state is also other, even when the state"
    " word is 'open' or 'on'. Examples: 'dim the porch lamp, on second thought scratch that' -> other; 'leave "
    "the loft blind lowered' -> other. Relative white-temperature changes use warmer or cooler. Setting a "
    'specific white tone such as soft white, warm white or daylight uses set_temperature.Read corrections as if'
    " only the final instruction was spoken. A pronoun can refer back to a device in the first part. 'lower the"
    " loft blind, no, raise it' is open. A polite 'can you' or 'would you' plus an imperative verb is a "
    'command. Shut/lower a blind is close. Raise a blind is open. Cooler means a relative increase in Kelvin '
    "and is always cooler when no specific tone or Kelvin is requested, including 'a bit cooler' and 'much "
    "cooler'. When 'no', 'actually' or 'I mean' introduces a replacement command, decide the action from that "
    "last command alone. Example: 'switch off the mudroom switch. No, switch it on' -> turn_on. A command to "
    "close or shut the blinds in the speaker's current room is close with scope this_room. Example: 'would you "
    "close the shades in this room for me' -> close."
)
SCOPE_GUIDANCE = (
    'Apply these rules in order. Use whole_house only for an explicit whole-home request, or an explicit '
    'all/every qualifier with no named device or area. Use named_room for a named area with a request for '
    'all/every/each/both of a kind, or when the utterance names an area and kind with no matching single '
    'device. If the user names a single device or group listed in the device choices, use one_device even when '
    'the name contains a room, unless the user explicitly asks for individual devices in the area. Use '
    'this_room for a generic kind with no explicit target, area, or whole-home qualifier. Examples with an '
    "exposed group called Den Ceiling Lights: 'switch off the den ceiling lights' -> one_device; 'switch off "
    "each den ceiling light' -> named_room; 'switch off the lights' -> this_room. Never select this_room when "
    'the user actually names a room from the allowed room values. If the named room and kind are given and '
    "there is no matching device choice, the scope is named_room even without 'all' or 'every'."
)

WRAPPER = 'The user said: "'
CANCEL = re.compile(
    r"[,.!?]\s*(?:(?:wait|actually|no)\b[\s,.!?]*)?"
    r"(?:cancel that(?: request| command)?|scratch that|never mind)[.!?\s]*$",
    re.IGNORECASE,
)
COVER = re.compile(
    r"\bpull (?P<direction>down|up) (?=[\w' -]{0,48}\b(?:shade|blind)s?\b)",
    re.IGNORECASE,
)
COVER_AFTER = re.compile(
    r"\bpull (?P<target>[\w' -]{0,48}\b(?:shade|blind)s?) (?P<direction>down|up)\b",
    re.IGNORECASE,
)
COVER_ACTION = {"down": "close", "up": "open"}


def normalize(text):
    if CANCEL.search(text):
        return "I cancel that request."
    text = COVER.sub(lambda match: COVER_ACTION[match["direction"].casefold()] + " ", text)
    return COVER_AFTER.sub(
        lambda match: f'{COVER_ACTION[match["direction"].casefold()]} {match["target"]}', text
    )


def context(value):
    if value.startswith(WRAPPER) and value.endswith('"'):
        return WRAPPER + normalize(value[len(WRAPPER):-1]) + '"'
    return normalize(value)



def is_voice_decision(payload):
    schema = payload.get("schema")
    contexts = payload.get("contexts")
    return (
        isinstance(schema, dict)
        and schema.keys() == VOICE_FIELDS
        and all(isinstance(field, dict) and field.get("type") == "enum" for field in schema.values())
        and isinstance(contexts, list)
        and bool(contexts)
        and all(isinstance(value, str) and value.startswith(WRAPPER) and value.endswith('"')
                for value in contexts)
    )


def apply_profile(payload):
    payload["schema"]["action"]["description"] = ACTION_GUIDANCE
    payload["schema"]["scope"]["description"] = SCOPE_GUIDANCE
    payload["contexts"] = [context(value) for value in payload["contexts"]]


class Backend:
    def __init__(self, origin, model_params):
        self.origin = origin.rstrip("/")
        self.model_params = model_params

    def open(self, path, data=None):
        headers = {"Content-Type": "application/json"} if data is not None else {}
        return urlopen(Request(self.origin + path, data=data, headers=headers), timeout=20)

    def decision(self, data):
        payload = json.loads(data)
        if isinstance(payload, dict) and is_voice_decision(payload):
            with self.open(MODELS) as response:
                models = json.load(response)["data"]
            if len(models) == 1 and models[0].get("meta", {}).get("n_params") == self.model_params:
                apply_profile(payload)
                data = json.dumps(payload).encode()
        return self.open(DECISION, data)


def handler(backend):
    class DecisionHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/health", MODELS):
                self.send_error(404)
                return
            self.forward(backend.open, self.path)

        def do_POST(self):
            if self.path != DECISION:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError
                data = self.rfile.read(length)
            except ValueError:
                self.send_error(400, "Invalid decision body length")
                return
            self.forward(backend.decision, data)

        def forward(self, request, arg):
            try:
                try:
                    response = request(arg)
                except HTTPError as error:
                    response = error
                with response:
                    data = response.read()
                    content_type = response.headers.get("Content-Type", "application/json")
                    status = response.code
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_error(400, "Invalid decision JSON")
                return
            except (OSError, KeyError, TypeError):
                self.send_error(502, "Decision backend unavailable")
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_request(self, code="-", size="-"):
            pass

    return DecisionHandler


def create_server(port, backend, model_params):
    return ThreadingHTTPServer(("127.0.0.1", port), handler(Backend(backend, model_params)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("backend")
    parser.add_argument("model_params", type=int)
    args = parser.parse_args()
    with create_server(args.port, args.backend, args.model_params) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
