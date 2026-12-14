"""Create a decision payload for the compact Gemma model's offline test."""
import argparse
import json
from pathlib import Path


ACTION_GUIDANCE = (
    "Classify the entire utterance. 'other' is mandatory for a command to do later, a time or condition, "
    "an instruction to keep the existing state, a canceled command, a question about state, "
    "or two separate actions. A direct command must be the user's final request. "
    "Examples: 'will you lower the loft blind at sunset' -> other; "
    "'keep the entry secured' -> other; 'close the porch shade then dim the floor lamp' -> other; "
    "'lower the studio blind. Sorry, raise it' -> open; "
    "'make the desk lamp warmer' -> warmer; 'turn off the kitchen lights now' -> turn_off."
)

REFINED_ACTION = (
    " A command followed by a cancellation such as 'scratch that' or 'never mind' is other. "
    "Leaving or keeping a device in its present state is also other, even when the state word is 'open' or "
    "'on'. Examples: 'dim the porch lamp, on second thought scratch that' -> other; "
    "'leave the loft blind lowered' -> other. Relative white-temperature changes use warmer or cooler. "
    "Setting a specific white tone such as soft white, warm white or daylight uses set_temperature."
)

SCOPE_GUIDANCE = (
    "Use whole_house for an explicit whole-home command or all devices of one kind with no named target. "
    "For every device of one kind in a named area use named_room, even when a group with a similar name exists. "
    "Use this_room for a kind with no explicit room and no whole-home qualifier. "
    "Use one_device for a particular named device or a named group treated as a single device. "
    "If no named device matches but a room and supported device kind are clear, use named_room."
)

REFINED_SCOPE = (
    "Apply these rules in order. Use whole_house only for an explicit whole-home request, or an explicit "
    "all/every qualifier with no named device or area. Use named_room for a named area with a request for "
    "all/every/each/both of a kind, or when the utterance names an area and kind with no matching single device. "
    "If the user names a single device or group listed in the device choices, use one_device even when the "
    "name contains a room, unless the user explicitly asks for individual devices in the area. "
    "Use this_room for a generic kind with no explicit target, area, or whole-home qualifier. "
    "Examples with an exposed group called Den Ceiling Lights: 'switch off the den ceiling lights' -> "
    "one_device; 'switch off each den ceiling light' -> named_room; 'switch off the lights' -> this_room."
)

STRICT_ACTION = (
    "Read corrections as if only the final instruction was spoken. A pronoun can refer back to a device "
    "in the first part. 'lower the loft blind, no, raise it' is open. "
    "A polite 'can you' or 'would you' plus an imperative verb is a command. "
    "Shut/lower a blind is close. Raise a blind is open. "
    "Cooler means a relative increase in Kelvin and is always cooler when no specific tone or Kelvin is requested, "
    "including 'a bit cooler' and 'much cooler'."
)

STRICT_SCOPE = (
    " Never select this_room when the user actually names a room from the allowed room values. "
    "If the named room and kind are given and there is no matching device choice, the scope is named_room "
    "even without 'all' or 'every'."
)

FINAL_COMMAND_GUIDANCE = (
    " When 'no', 'actually' or 'I mean' introduces a replacement command, decide the action from that last "
    "command alone. Example: 'switch off the mudroom switch. No, switch it on' -> turn_on. "
    "A command to close or shut the blinds in the speaker's current room is close with scope this_room. "
    "Example: 'would you close the shades in this room for me' -> close."
)

PROFILES = {
    "examples": (ACTION_GUIDANCE, SCOPE_GUIDANCE),
    "refined": (ACTION_GUIDANCE + REFINED_ACTION, REFINED_SCOPE),
    "strict": (ACTION_GUIDANCE + REFINED_ACTION + STRICT_ACTION, REFINED_SCOPE + STRICT_SCOPE),
    "final-command": (
        ACTION_GUIDANCE + REFINED_ACTION + STRICT_ACTION + FINAL_COMMAND_GUIDANCE,
        REFINED_SCOPE + STRICT_SCOPE,
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="examples")
    args = parser.parse_args()
    payload = json.loads(args.fixture.read_text(encoding="utf-8"))
    action, scope = PROFILES[args.profile]
    payload["schema"]["action"]["description"] = action
    payload["schema"]["scope"]["description"] = scope
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
