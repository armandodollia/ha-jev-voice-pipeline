"""What a chat's messages say about the chat: which one it is, and which job the last message belongs to."""
import hashlib

# "yes, go on" or "do the second one" says nothing about how hard the work is.
SHORT_REPLY = 60


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def fingerprint(*texts):
    """Tells texts apart without keeping them."""
    return hashlib.sha256("\0".join(texts).encode("utf-8", "replace")).hexdigest()[:32]


def _texts(messages, role):
    """(position, text) of the messages of a role that have text."""
    for position, message in enumerate(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("role") == role and (text := text_of(message.get("content")).strip()):
            yield position, text


def id_from_opening(messages, client):
    """An ID for a client that sends none. Each request repeats the whole chat, so its opening tells chats apart."""
    _, first = next(_texts(messages, "user"), (0, ""))
    if not first:
        return ""
    _, system = next(_texts(messages, "system"), (0, ""))
    return "opening-" + fingerprint(str(client), system, first)


def goes_on(messages):
    """Whether a model has replied before. Two new chats can open with the same words."""
    return any(isinstance(m, dict) and m.get("role") == "assistant" for m in (messages if isinstance(messages, list) else []))


def job(messages):
    """(text, position) of the message that asked for the current work: the last one that is more than a short reply."""
    said = list(_texts(messages, "user"))
    asked = [(text, position) for position, text in said if len(text) > SHORT_REPLY]
    if asked:
        return asked[-1]
    return (said[-1][1], said[-1][0]) if said else ("", 0)
