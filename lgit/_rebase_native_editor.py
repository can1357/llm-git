"""Trusted, standalone sequence editor for the private native rebase."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections import Counter
from pathlib import Path


def write_atomic(path: Path, data: bytes) -> None:
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    write_atomic(path, json.dumps(data, separators=(",", ":")).encode())


def _boundary_oids(names: set[bytes]) -> dict[bytes, str]:
    if not names:
        return {}
    if any(not re.fullmatch(rb"[a-f0-9]{4,64}", name) for name in names):
        raise ValueError("unrecognized native reset or merge label")
    ordered = sorted(names)
    result = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname) %(objecttype)"],
        input=b"\n".join(ordered) + b"\n",
        capture_output=True,
        check=True,
    )
    output = result.stdout.splitlines()
    if len(output) != len(ordered) or any(not row.endswith(b" commit") for row in output):
        raise ValueError("native todo has an invalid boundary commit")
    return {name: row.split()[0].decode() for name, row in zip(ordered, output, strict=True)}


def _parse(raw: bytes, target: str, selected: dict[str, list[str]]):
    """Decode Git's generated graph, discarding every subject and renaming labels."""
    instructions = []
    labels = {b"onto"}
    boundaries = set()
    for line in raw.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith(b"#"):
            continue
        op = fields[0]
        if op == b"label" and len(fields) == 2:
            labels.add(fields[1])
        elif op == b"reset" and len(fields) >= 2 and (len(fields) == 2 or fields[2] == b"#"):
            if fields[1] not in labels:
                boundaries.add(fields[1])
        elif op == b"merge" and len(fields) >= 4 and fields[1] == b"-C":
            if b"#" in fields:
                fields = fields[: fields.index(b"#")]
            if len(fields) < 4:
                raise ValueError("native merge has no other parent")
            boundaries.update(label for label in fields[3:] if label not in labels)
        elif (op == b"pick" and len(fields) >= 2) or (op == b"noop" and len(fields) == 1):
            pass
        else:
            raise ValueError(f"unsupported native todo operation {op!r}")
        instructions.append(fields)

    boundary_oids = _boundary_oids(boundaries)
    sorted_oids = sorted(selected)
    actions = {}
    specs = {b"onto": target}
    names = {b"onto": "onto"}
    head = target
    commands: list[tuple[str, str | None]] = []

    def oid_for(token: bytes) -> str:
        prefix = token.decode("ascii")
        pos = bisect_left(sorted_oids, prefix)
        if (
            pos == len(sorted_oids)
            or not sorted_oids[pos].startswith(prefix)
            or (pos + 1 < len(sorted_oids) and sorted_oids[pos + 1].startswith(prefix))
        ):
            raise ValueError(f"unknown or ambiguous native action {prefix!r}")
        return sorted_oids[pos]

    def lookup(token: bytes) -> tuple[str, str]:
        if token in specs:
            return specs[token], names[token]
        oid = boundary_oids[token]
        return oid, oid

    for fields in instructions:
        op = fields[0]
        if op == b"label":
            token = fields[1]
            # `onto` is a fixed label supplied by Git, not from a subject.
            if token == b"onto" and head != target:
                raise ValueError("native todo redefines its onto label")
            if token in names and token != b"onto":
                raise ValueError("duplicate native todo label")
            specs[token] = head
            name = names.setdefault(token, f"lgit-r{len(names)}")
            commands.append((f"label {name}", None))
        elif op == b"reset":
            head, name = lookup(fields[1])
            commands.append((f"reset {name}", None))
        elif op in {b"pick", b"merge"}:
            merge = op == b"merge"
            oid = oid_for(fields[2 if merge else 1])
            if oid in actions or merge != (len(selected[oid]) > 1):
                raise ValueError(f"native todo action disagrees with selected commit {oid}")
            other = [lookup(token) for token in fields[3:]] if merge else []
            if merge and len(other) + 1 != len(selected[oid]):
                raise ValueError(f"native todo changed the parent count of merge {oid}")
            parents = [head, *(spec for spec, _ in other)]
            if merge and any(
                projected != ":" + old if old in selected else projected not in (old, target)
                for old, projected in zip(selected[oid], parents, strict=True)
            ):
                raise ValueError(f"native todo changed the ordered parent roles of merge {oid}")
            actions[oid] = ("merge" if merge else "pick", parents)
            command = f"merge -C {oid} " + " ".join(name for _, name in other) if merge else f"pick {oid}"
            commands.append((command, oid))
            head = ":" + oid
        else:
            commands.append(("noop", None))

    if actions.keys() != selected.keys():
        missing = ", ".join(sorted(selected.keys() - actions.keys())[:5])
        raise ValueError(f"native todo omitted selected commit(s): {missing}")
    return commands, actions, head


def _reorder(actions: dict[str, tuple[str, list[str]]], tip: str, order: list[str], target: str):
    """Allow pick permutations along linear spans; retain branch/merge edge roles."""
    used = Counter(parent for _, parents in actions.values() for parent in parents)
    used[tip] += 1
    span: dict[str, str] = {}
    slots: dict[str, list[str]] = {}
    for oid, (kind, parents) in actions.items():
        first = parents[0]
        if kind == "pick" and first.startswith(":") and first[1:] in span and used[first] == 1:
            start = span[first[1:]]
        else:
            start = oid
        if kind == "pick":
            span[oid] = start
            slots.setdefault(start, []).append(oid)
    requested: dict[str, list[str]] = {start: [] for start in slots}
    for oid in order:
        if oid in span:
            requested[span[oid]].append(oid)
    aliases = {
        ":" + slot: ":" + oid
        for start, chain in slots.items()
        for slot, oid in zip(chain, requested[start], strict=True)
    }
    projection = {
        aliases.get(":" + oid, ":" + oid)[1:]: (kind, [aliases.get(parent, parent) for parent in parents])
        for oid, (kind, parents) in actions.items()
    }
    tip = aliases.get(tip, tip)
    referenced = {parent for _, parents in projection.values() for parent in parents}
    commands: list[tuple[str, str | None]] = [("label onto", None)]
    seen: dict[str, str] = {}
    head = target

    def ref_for(spec: str) -> str:
        if spec == target:
            return "onto"
        if spec.startswith(":"):
            if spec not in seen:
                raise ValueError(f"reorder uses parent {spec[1:]} before it is replayed")
            return seen[spec]
        return spec

    for count, oid in enumerate(order):
        kind, parents = projection[oid]
        first, *other = parents
        first_ref = ref_for(first)
        if first != head:
            commands.append((f"reset {first_ref}", None))
        command = f"merge -C {oid} " + " ".join(map(ref_for, other)) if kind == "merge" else f"pick {oid}"
        commands.append((command, oid))
        head = ":" + oid
        if head in referenced or head == tip:
            label = f"lgit-r{count}"
            commands.append((f"label {label}", None))
            seen[head] = label
    if head != tip:
        commands.append((f"reset {ref_for(tip)}", None))
    return commands, projection, tip


def compile_todo(raw: bytes, target: str, selected: dict[str, list[str]], order: list[str]):
    commands, actions, tip = _parse(raw, target, selected)
    if order:
        commands, actions, tip = _reorder(actions, tip, order, target)
    # Offsets delimit exactly the suffix Git may consume at each trusted stop.
    payload = bytearray()
    records = []
    for command, oid in commands:
        payload.extend(command.encode("ascii") + b"\n")
        if oid is not None:
            action_end = len(payload)
            payload.extend(b"break\n")
            kind, parents = actions[oid]
            records.append(
                {
                    "oid": oid,
                    "kind": kind,
                    "parents": parents,
                    "original_parents": selected[oid],
                    "command": command,
                    "action_end": action_end,
                    "break_end": len(payload),
                }
            )
    return bytes(payload), {"actions": records, "tip": tip, "script": payload.decode("ascii")}


def _main() -> None:
    state = Path(os.environ["LGIT_NATIVE_STATE"])
    todo = Path(sys.argv[1])
    request = json.loads((state / "request.json").read_bytes())
    try:
        script, graph = compile_todo(todo.read_bytes(), request["target"], request["selected"], request["order"])
        encoded = json.dumps(graph, separators=(",", ":")).encode()
        write_atomic(state / "graph.json", encoded)
        write_atomic(state / "graph.sha256", hashlib.sha256(encoded).hexdigest().encode())
        write_atomic(todo, script)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        write_json(state / "editor-error.json", str(exc))
        raise SystemExit(f"lgit sequence editor: {exc}") from None


if __name__ == "__main__":
    _main()
