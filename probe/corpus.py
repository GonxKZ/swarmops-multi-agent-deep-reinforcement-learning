"""Spoils an episode in many ways, and writes down what Python says of each one."""

import base64
import gzip
import json
from pathlib import Path

from swarmops.replay.files import unpack

WHOLE = json.loads(gzip.decompress(Path("viewer/tests/episodes/eventful.swarm.json.gz").read_bytes()))
MARK = "@@HERE@@"
TOKENS = [
    "null", "true", "false", '""', '"x"', "0", "-0", "-1", "1", "2", "1.5", "1.0", "1e0", "1e2", "3e-1",
    "9007199254740991", "9007199254740992", "9223372036854775808", "1e400", "-1e400", "[]", "{}", "[0]", "[[0]]",
    '"\\ud800"', '"\\u0000"', "NaN", "Infinity", "01",
]  # fmt: skip


def paths(node, at=()):
    yield at, node
    if isinstance(node, dict):
        for key, value in node.items():
            yield from paths(value, (*at, key))
    elif isinstance(node, list) and node:
        for key in sorted({0, len(node) // 2, len(node) - 1}):
            yield from paths(node[key], (*at, key))


def changed(at, act):
    whole = json.loads(json.dumps(WHOLE))
    node = whole
    for key in at[:-1]:
        node = node[key]
    act(node, at[-1])
    return json.dumps(whole)


def cases():
    text = json.dumps(WHOLE)
    for at, value in paths(WHOLE):
        name = ".".join(map(str, at)) or "(all)"
        tokens = list(TOKENS)
        if isinstance(value, int) and not isinstance(value, bool):
            tokens += [f"{value}.0", f"{value}e0"]
        for token in tokens:
            if at:
                raw = changed(at, lambda node, key: node.__setitem__(key, MARK)).replace(f'"{MARK}"', token)
            else:
                raw = token
            yield f"{name} = {token}", raw.encode()
        if at:
            yield f"{name} removed", changed(at, lambda node, key: node.__delitem__(key)).encode()
        if isinstance(value, dict):
            raw = changed((*at, "extra"), lambda node, key: node.__setitem__(key, 1))
            yield f"{name} with one more key", raw.encode()
    yield "BOM", b"\xef\xbb\xbf" + text.encode()
    yield "blanks before", b" \n" + text.encode()
    yield "blanks after", text.encode() + b" \n"
    yield "comma after", text.encode() + b","
    yield "NUL after", text.encode() + b"\0"
    yield "robots twice, wrong first", b'{"robots": 9, ' + text.encode()[1:]
    yield "robots twice, wrong last", text.encode()[:-1] + b', "robots": 9}'
    yield "UTF-16", text.encode("utf-16")
    yield "another wall", changed(("floor", "rows", 0), lambda node, key: node.__setitem__(key, "#.........")).encode()
    yield "a wall less", changed(("floor", "rows", 3), lambda node, key: node.__setitem__(key, "..........")).encode()
    squeezed = gzip.compress(text.encode())
    yield "gzip twice in a row", squeezed + gzip.compress(b"")
    yield "gzip of gzip", gzip.compress(squeezed)
    yield "gzip and zeros", squeezed + b"\0" * 8
    yield "half a header", squeezed[:5]


with Path("corpus.jsonl").open("w") as file:
    count = crashes = 0
    for what, data in cases():
        try:
            unpack(data)
            said = None
        except ValueError as error:
            said = str(error)
        except Exception as error:  # noqa: BLE001
            said = f"CRASH {error!r}"[:300]
            crashes += 1
            print("Python does not refuse, it crashes:", what, said)
        count += 1
        file.write(json.dumps({"what": what, "data": base64.b64encode(data).decode(), "python": said}) + "\n")
print(count, "files,", crashes, "crashes in Python")
