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


def _texts(messages, role):
    """(position, text) of the messages of a role that have text."""
    for position, message in enumerate(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("role") == role and (text := text_of(message.get("content")).strip()):
            yield position, text


def ids_from_opening(messages, client):
    """IDs for a client that sends none, the most certain one first. Each request repeats the whole chat, so its opening tells
    chats apart. A chat that has no reply yet has one ID. After the first reply it has two, because another chat can open with
    the same words but does not get the same reply."""
    position, first = next(_texts(messages, "user"), (0, ""))
    if not first:
        return []
    _, system = next(_texts(messages, "system"), (0, ""))
    opening = "opening-" + fingerprint(str(client), system, first)
    reply = next((m for m in messages[position + 1:] if isinstance(m, dict) and m.get("role") == "assistant"), None)
    if reply is None:
        return [opening]
    said = json.dumps([text_of(reply.get("content")), reply.get("tool_calls")], sort_keys=True, default=str)
    return ["chat-" + fingerprint(opening, said), opening]


def job(messages):
    """(text, position) of the message that asked for the current work: the last one that is more than a short reply, or the
    first one if none is."""
    said = [(text, position) for position, text in _texts(messages, "user")]
    asked = [one for one in said if len(one[0]) > SHORT_REPLY]
    return asked[-1] if asked else said[0] if said else ("", 0)
