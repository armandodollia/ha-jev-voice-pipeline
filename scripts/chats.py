"""What a chat's messages say about the chat: which one it is, and which job the last message belongs to."""
import hashlib
import json

from gvs5h_routing import extract_text_and_media

# "yes, go on" or "do the second one" says nothing about how hard the work is.
SHORT_REPLY = 60


def text_of(content):
    return extract_text_and_media(content)[0]


def fingerprint(*texts):
    """Tells texts apart without keeping them."""
    return hashlib.sha256("\0".join(texts).encode("utf-8", "replace")).hexdigest()[:32]


def _of(messages, *roles):
    """(position, message) of each message with one of these roles."""
    return [(position, message) for position, message in enumerate(messages if isinstance(messages, list) else [])
            if isinstance(message, dict) and message.get("role") in roles]


def _said(messages, role):
    """(position, text) of each message of a role that has text."""
    return [(position, text) for position, message in _of(messages, role) if (text := text_of(message.get("content")).strip())]


def has_reply(messages):
    """Whether anything answers the first message of the user. A greeting before it does not."""
    asked = _said(messages, "user")
    return bool(asked) and any(position > asked[0][0] for position, _ in _of(messages, "assistant"))


def ids(messages, client):
    """IDs of a chat whose client sends none, the latest first. Each request repeats the whole chat, so there is one ID for the
    chat up to each message of the user, and one up to the start of each reply. Two chats share only the IDs from before they
    differ. Later steps of a reply add none, because clients shorten them."""
    system = next((text for _, text in _said(messages, "system")), "")
    found, replied = [], True
    for _, message in _of(messages, "user", "assistant"):
        text = text_of(message.get("content")).strip()
        if message["role"] == "user" and text:
            found.append(fingerprint(found[-1] if found else fingerprint(str(client), system), "user", text))
            replied = False
        elif message["role"] == "assistant" and not replied:
            calls = json.dumps(message.get("tool_calls"), sort_keys=True)
            found.append(fingerprint(found[-1], "assistant", text, calls))
            replied = True
    return found[::-1]


def job(messages):
    """(text, position) of the message that asked for the current work: the last one that is more than a short reply, or the
    first one if none is."""
    said = [(text, position) for position, text in _said(messages, "user")]
    asked = [one for one in said if len(one[0]) > SHORT_REPLY]
    return asked[-1] if asked else said[0] if said else ("", 0)
