"""Measurements that tell text that goes in circles from text that moves on: how well it compresses, how often it says the
same thing, and how much of its second half is new. The loop model weighs them, so a change here needs new weights."""
import re
import zlib

TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\w\s]")
SENTENCE_END = re.compile(r"(?<=[.!?:])\s+|\n+")
DOUBT = re.compile(r"\b(?:wait|but|alternatively|hmm|maybe|actually|again|however)\b", re.I)
SHORTEST_SENTENCE = 12


def _tokens(text):
    return [token.lower() for token in TOKEN.findall(text)]


def _runs(tokens, length):
    """All runs of `length` tokens, overlapping."""
    return list(zip(*(tokens[i:] for i in range(length))))


def _share(count, total):
    return count / max(1, total)


def _new(before, after):
    """Share of `after` that is not in `before`."""
    known = set(before)
    return _share(sum(item not in known for item in after), len(after))


def _distinct(items):
    return _share(len(set(items)), len(items))


def _packed(raw, level=6):
    return len(zlib.compress(raw, level))


def _words(tokens):
    return [token for token in tokens if token[0].isalpha() and len(token) > 3]


def _numbers(tokens):
    return [token for token in tokens if token[0].isdigit()]


def _shapes(tokens):
    """The same tokens, with every number alike."""
    return ["0" if token[0].isdigit() else token for token in tokens]


def _compression(text):
    raw = text.encode("utf-8", "replace")
    first, second = (half.encode("utf-8", "replace") for half in _halves(text))
    return {"zlib": _share(_packed(raw), len(raw)), "zlib_second": _share(_packed(second), len(second)),
            "zlib_gain": _share(_packed(first + second, 9), _packed(first, 9) + _packed(second, 9))}


def _halves(text):
    return text[:len(text) // 2], text[len(text) // 2:]


def _sentences(text):
    sentences = [s.strip().lower() for s in SENTENCE_END.split(text) if len(s.strip()) > SHORTEST_SENTENCE]
    bags = [frozenset(token for token in TOKEN.findall(s) if token[0].isalnum()) for s in sentences]
    late = range(len(bags) // 2, len(bags))
    closest = [max((_share(len(bags[i] & earlier), len(bags[i] | earlier)) for earlier in bags[:i]), default=0) for i in late]
    return {"dup_sentences": _share(len(sentences) - len(set(sentences)), len(sentences)),
            "near_sentences": _share(sum(closest), len(closest)),
            "sentence_len": _share(sum(map(len, sentences)), len(sentences)) / 100}


def _make_up(text, tokens):
    lines = text.split("\n")
    kinds = {"alpha": str.isalpha, "digits": str.isdigit, "punct": lambda first: not first.isalnum() and first != "_"}
    return {**{name: _share(sum(is_kind(token[0]) for token in tokens), len(tokens)) for name, is_kind in kinds.items()},
            "types": _distinct(tokens), "chars_per_token": _share(len(text), len(tokens)),
            "newlines": _share(len(lines) - 1, len(text)),
            "indented": _share(sum(line.startswith(("  ", "\t")) for line in lines), len(lines)),
            "wait": _share(len(DOUBT.findall(text)), len(tokens)) * 100}


def _repetition(text, tokens):
    first, second = map(_tokens, _halves(text))
    two_thirds = 2 * (len(text) // 3)
    before, last = _tokens(text[:two_thirds]), _tokens(text[two_thirds:])
    out = {"new_words": _new(_words(first), _words(second)), "new_word_types": _new(_words(first), set(_words(second))),
           "new_number_types": _new(_numbers(first), set(_numbers(second)))}
    for n in (2, 3, 5, 8, 13):
        out[f"distinct{n}"] = _distinct(_runs(tokens, n))
        out[f"new{n}"] = _new(_runs(first, n), _runs(second, n))
    for n in (3, 5, 13):
        out[f"new{n}_last"] = _new(_runs(before, n), _runs(last, n))
        out[f"shape_distinct{n}"] = _distinct(_runs(_shapes(tokens), n))
        out[f"shape_new{n}"] = _new(_runs(_shapes(first), n), _runs(_shapes(second), n))
    return out


def features(text):
    """{name: value} for the last part of what a model thought."""
    tokens = _tokens(text)
    return {**_compression(text), **_sentences(text), **_make_up(text, tokens), **_repetition(text, tokens)}
