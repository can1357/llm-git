"""Scoped, stateless oracle calls; evidence, rulings and their checks live in the transaction."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
from base64 import b64decode, b64encode
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from . import api
from .errors import GitError, LgitError
from .rebase_plan import native_action, native_git_env
from .rebase_types import Resolution, Stage, Stop, write_json
from .rebase_workspace_git import is_private_checkout, object_sizes, present_objects, read_objects, store_bytes
from .templates import render_rebase_prompt

if TYPE_CHECKING:
    from .config import CommitConfig

MAX_LOOKUP = 8_000
MAX_SCOPED_BLOB = 256_000
_MAX_LOOKUP_LINES = 100
_MAX_CACHED_TEXTS = 8
MAX_FILES = 48
MAX_ORACLE_INPUT = 192_000
MAX_INTENT = 8_000
_HISTORY_BYTES = 24_000
_HISTORY_FACTS = 32
_WATCHES_PER_PATH = 12
_MAX_FAMILY_WATCHES = 96
_INDEX_BLOB_BYTES = 16_000
_INDEX_SAMPLE_BYTES = 8_000_000
_SYMBOL = re.compile(rb"(?<![A-Za-z0-9_$])[A-Za-z_$][A-Za-z0-9_$]{3,63}(?=[ \t]*\()")
REGULAR = frozenset({"100644", "100755"})
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_GIT_TIMEOUT = 4
_PROTOCOL = 1


class ProtocolError(ValueError):
    """Unusable model output or unavailable scoped evidence; never a routing decision."""


class EvidenceLimit(ProtocolError):
    """An authorized lookup whose full result would not fit the evidence budget."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def path_id(path: bytes) -> str:
    return "file-" + hashlib.sha256(path).hexdigest()[:20]


def encode_path(path: bytes) -> str:
    return b64encode(path).decode("ascii")


def display(path: bytes) -> str:
    return repr(os.fsdecode(path))


def safe_path(path: bytes) -> bool:
    return b"\0" not in path and all(part.lower() not in (b"", b".", b"..", b".git") for part in path.split(b"/"))


def fields(value: Any, required: set[str], optional: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - (optional or set()):
        raise ProtocolError("missing or unexpected protocol fields")
    return value


def string(value: Any, limit: int, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()) or "\0" in value:
        raise ProtocolError("invalid protocol string")
    try:
        if len(value.encode()) <= limit:
            return value
    except UnicodeEncodeError:
        pass
    raise ProtocolError("oversized or invalid UTF-8 protocol string")


def strings(value: Any, limit: int, item_limit: int, *, minimum: int = 0) -> list[str]:
    if not isinstance(value, list) or not minimum <= len(value) <= limit:
        raise ProtocolError("invalid protocol list")
    result = [string(item, item_limit) for item in value]
    if len(set(result)) != len(result):
        raise ProtocolError("duplicate protocol list members")
    return result


def referenced(value: Any, allowed: set[str], *, minimum: int = 1) -> list[str]:
    items = strings(value, MAX_FILES, 128, minimum=minimum)
    if not set(items) <= allowed:
        raise ProtocolError("response cited unauthorized evidence or paths")
    return items


def read_git(work: Path, args: Sequence[str], *, data: bytes | None = None) -> bytes:
    env = native_git_env(private=is_private_checkout(work))
    env["GIT_ALLOW_PROTOCOL"] = ""
    try:
        result = subprocess.run(
            ["git", "--literal-pathspecs", "-c", "core.quotePath=true", *args],
            cwd=work,
            env=env,
            input=data,
            capture_output=True,
            timeout=_GIT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"scoped {args[0]} evidence read failed ({type(exc).__name__})") from exc
    if result.returncode:
        raise GitError(f"scoped {args[0]} evidence returned exit {result.returncode}")
    return result.stdout


def tree_entries(work: Path, commit: str, paths: Sequence[bytes]) -> dict[bytes, Stage]:
    if not paths:
        return {}
    if not _OID.fullmatch(commit) or any(not safe_path(path) for path in paths):
        raise ProtocolError("unbound Git tree or path")
    wanted = set(paths)
    raw = read_git(work, ["ls-tree", "-z", "--full-tree", commit, "--", *(os.fsdecode(path) for path in paths)])
    found = {}
    for row in raw.split(b"\0"):
        meta, _, path = row.partition(b"\t")
        if path in wanted:
            mode, _, oid = meta.decode("ascii").split()
            found[path] = Stage(mode, oid)
    return found


def _index_snapshot(work: Path, paths: Sequence[bytes]) -> tuple[dict[bytes, Stage], set[bytes]]:
    if not paths:
        return {}, set()
    raw = read_git(work, ["ls-files", "--stage", "-z", "--", *(os.fsdecode(path) for path in paths)])
    wanted = set(paths)
    found = {}
    unmerged = set()
    for row in raw.split(b"\0"):
        meta, _, path = row.partition(b"\t")
        if path in wanted:
            mode, oid, number = meta.decode("ascii").split()
            if number == "0":
                found[path] = Stage(mode, oid)
            else:
                unmerged.add(path)
    return found, unmerged


def _index_entries(work: Path, paths: Sequence[bytes]) -> dict[bytes, Stage]:
    return _index_snapshot(work, paths)[0]


def _read_blob(work: Path, oid: str) -> bytes | None:
    if not _OID.fullmatch(oid):
        raise ProtocolError("unbound Git object ID")
    if object_sizes(work, "blob", [oid])[oid] > MAX_SCOPED_BLOB:
        return None
    return read_objects(work, "blob", [oid])[oid]


def as_text(data: bytes | None) -> str:
    if data is None or b"\0" in data:
        raise ProtocolError("scoped text unavailable, binary or over the size limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError("scoped text is not UTF-8") from exc


def _commit_infos(work: Path, oids: Sequence[str]) -> dict[str, dict[str, Any]]:
    if any(not _OID.fullmatch(oid) for oid in oids):
        raise ProtocolError("unbound commit ID")
    oids = tuple(dict.fromkeys(oids))
    sized = object_sizes(work, "commit", oids)
    raw = read_objects(work, "commit", (oid for oid in oids if sized[oid] <= 128_000))
    oversized = [oid for oid in oids if oid not in raw]
    infos = {}
    if oversized:
        parents = read_git(
            work,
            ["rev-list", "--no-walk=unsorted", "--parents", "--stdin"],
            data=("\n".join(oversized) + "\n").encode("ascii"),
        )
        for oid, *ordered in (row.decode("ascii").split() for row in parents.splitlines()):
            infos[oid] = {"oid": oid, "parents": ordered, "message": "[oversized commit message omitted]"}
    for oid, content in raw.items():
        head, _, message = content.partition(b"\n\n")
        infos[oid] = {
            "oid": oid,
            "parents": [row[7:].decode("ascii") for row in head.split(b"\n") if row.startswith(b"parent ")],
            "subject": message.partition(b"\n")[0][:500].decode("utf-8", "replace"),
            "message": message[:2400].decode("utf-8", "replace"),
        }
    return infos


def _commit_info(work: Path, oid: str) -> dict[str, Any]:
    return _commit_infos(work, (oid,))[oid]


def _lf_lines(text: str, offset: int = 0) -> Iterator[str]:
    while offset < len(text):
        end = text.find("\n", offset) + 1
        if not end:
            yield text[offset:]
            return
        yield text[offset:end]
        offset = end


def _line_offset(text: str, line: int) -> int:
    offset = 0
    for _ in range(line):
        offset = text.find("\n", offset) + 1
        if not offset:
            return len(text)
    return offset


def _symbol_matches(text: str, pattern: re.Pattern[str], start: int, budget: int) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for i, row in enumerate(_lf_lines(text, _line_offset(text, start)), start):
        if not pattern.search(row):
            continue
        if len(matches) == 20:
            return {"matches": matches, "next_start": i}
        match: dict[str, Any] = {"line": i, "text": row.removesuffix("\n").removesuffix("\r")}
        cost = len(canonical(match)) + 1
        if cost > budget:
            if matches:
                return {"matches": matches, "next_start": i}
            # Keep the location useful even if a single unbroken line cannot be shown.
            match = {"line": i, "text_omitted": True}
            cost = len(canonical(match)) + 1
        matches.append(match)
        budget -= cost
    return {"matches": matches}


@dataclass(slots=True)
class Evidence:
    """Fixed stop-local authority for read-only lookups, distinct from edit authority."""

    stop: Stop
    paths: dict[str, bytes]
    commits: set[str]
    blob_paths: dict[str, set[str]]
    action: dict[str, Any]
    siblings: dict[str, dict[str, Any]]
    future: dict[str, list[dict[str, Any]]]
    _lookup_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    opaque: set[str] = field(default_factory=set)
    _history_commits: dict[str, set[str]] = field(default_factory=dict)
    _history_paths: dict[str, bytes] = field(default_factory=dict)
    _history_pairs: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    _tree_blob_refs: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    _preimages: dict[str, bytes] = field(default_factory=dict)
    _preimage_refs: dict[str, str] = field(default_factory=dict)
    _texts: dict[str, str] = field(default_factory=dict)
    reorder_owners: dict[str, str] = field(default_factory=dict)

    @classmethod
    def gather(cls, stop: Stop, files: Sequence[bytes]) -> Evidence:
        paths = {path_id(path): path for path in files}
        commits = {stop.head, stop.plan.source, stop.plan.cut, stop.plan.target}
        action: dict[str, Any] = {"phase": stop.phase, "current": {"oid": stop.head}}
        siblings: dict[str, dict[str, Any]] = {}
        future: dict[str, list[dict[str, Any]]] = {}
        blobs: dict[str, set[str]] = {}
        for conflict in stop.conflicts:
            fid = path_id(conflict.path)
            if fid in paths:
                for stage in (conflict.base, conflict.current, conflict.incoming):
                    if stage and stage.mode in REGULAR:
                        blobs.setdefault(stage.oid, set()).add(fid)
        if live := stop.live:
            commits = {live.head, *live.incoming, *live.bases}
            if live.source:
                commits.add(live.source)
            infos = _commit_infos(stop.work, tuple(sorted(commits)))
            action.update(
                operation=live.kind,
                current=infos[live.head],
                base_commits=[infos[oid] for oid in live.bases],
                incoming_commits=[infos[oid] for oid in live.incoming],
                operation_source=infos[live.source] if live.source else None,
                stage_authority=(
                    "The frozen index stages are authoritative. HEAD is contextual, not an identified stage side."
                    if live.kind == "unknown"
                    else "Commit roles are pinned operation metadata. Use the exact stage objects for conflict bytes."
                ),
            )
        elif stop.original:
            infos = _commit_infos(stop.work, (stop.original, stop.head))
            old, current = infos[stop.original], infos[stop.head]
            action.update(original=old, current=current)
            commits.update([stop.original, *old["parents"], *current["parents"]])
            if stop.phase in {"replay", "checkpoint"} and (stop.state_dir / "native" / "request.json").is_file():
                native = native_action(stop.work, stop.state_dir, stop.plan, stop.original)
                action["action_kind"] = native.kind
                action["projected_parents"] = native.expected_parents
                action["current_parents"] = native.current_parents
                action["before"] = native.before
                action["disposition"] = native.disposition
                commits.update([*native.expected_parents, *native.current_parents])
                if len(native.current_parents) == 2:
                    try:
                        bases = (
                            read_git(stop.work, ["merge-base", "--all", *native.current_parents]).decode().splitlines()
                        )
                    except GitError:
                        bases = []
                    action["actual_merge_bases"] = bases
                    commits.update(bases)
                elif native.kind == "pick":
                    action["actual_merge_bases"] = native.original_parents[:1]
            if old["parents"]:
                parent = old["parents"][0]
                changed = read_git(
                    stop.work,
                    ["diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-r", "-z", parent, stop.original],
                )
                dirs = {path.rpartition(b"/")[0] for path in files}
                stems = {path.rpartition(b"/")[-1].split(b".", 1)[0] for path in files}
                unmerged = {conflict.path for conflict in stop.conflicts}
                related = (
                    path
                    for path in changed.split(b"\0")
                    if path not in files
                    and path not in unmerged
                    and safe_path(path)
                    and (path.rpartition(b"/")[0] in dirs or any(stem and stem in path for stem in stems))
                )
                scoped = list(islice(related, max(0, min(8, MAX_FILES - len(paths)))))
                staged, unmerged = _index_snapshot(stop.work, scoped)
                scoped = [path for path in scoped if path not in unmerged]
                before = tree_entries(stop.work, parent, scoped)
                after = tree_entries(stop.work, stop.original, scoped)
                for path in scoped:
                    fid = path_id(path)
                    paths[fid] = path
                    row: dict[str, Any] = {"file_id": fid, "path": os.fsdecode(path)}
                    for name, item in (
                        ("before", before.get(path)),
                        ("after", after.get(path)),
                        ("staged", staged.get(path)),
                    ):
                        if item:
                            if item.mode in REGULAR:
                                blobs.setdefault(item.oid, set()).add(fid)
                            row[name] = {"oid": item.oid, "mode": item.mode}
                    siblings[fid] = row
        return cls(stop, paths, commits, blobs, action, siblings, future)

    def siblings_unchanged(self) -> bool:
        current, unmerged = _index_snapshot(self.stop.work, [self.paths[fid] for fid in self.siblings])
        return not unmerged and all(
            current.get(self.paths[fid])
            == (Stage(staged["mode"], staged["oid"]) if (staged := row.get("staged")) else None)
            for fid, row in self.siblings.items()
        )

    def hydrate(self, dossier: dict[str, Any], scopes: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Select stop-relevant, citable facts and authorize only their pinned file/revision pairs."""
        self.future.clear()
        self.reorder_owners.clear()
        self._history_commits.clear()
        self._history_paths.clear()
        self._history_pairs.clear()
        self._lookup_cache.clear()
        if self.stop.live:
            return {}
        graph = _dossier_index(self.stop.state_dir, dossier["index_digest"])
        actions = graph["actions"]
        position = {oid: i for i, oid in enumerate(dossier["action_index"])}
        here = position.get(self.stop.original, len(position))
        plan = self.stop.plan
        emitted = set(plan.commits) - (set() if plan.preserve_merges else set(plan.merges))
        source_position = {oid: i for i, oid in enumerate(plan.commits)} if plan.pure_reorder else {}
        source_here = source_position.get(self.stop.original or "", -1)
        upstream = set(graph["upstream"])
        choices = {}
        for fid in scopes:
            if fid in self.opaque:
                continue
            path = os.fsdecode(self.paths[fid])
            exact = graph["by_path"].get(path, ())
            later = sorted(
                (oid for oid in exact if oid in emitted and position.get(oid, -1) > here), key=position.__getitem__
            )
            visible = dict.fromkeys(later[:2] + later[-2:])
            if visible:
                later_actions = []
                for oid in visible:
                    parents = actions[oid]["parents"][:1]
                    row = {
                        "oid": oid,
                        "subject": actions[oid]["subject"],
                        "first_parent": parents[0] if parents else None,
                    }
                    if source_here >= 0:
                        row["source_relation"] = (
                            "earlier_in_source" if source_position[oid] < source_here else "later_in_source"
                        )
                    later_actions.append(row)
                    self._authorize_history(fid, fid, oid, parents)
                self.future[fid] = later_actions
            buckets: dict[str, list[tuple[int, str, list[tuple[int, dict[str, Any]]]]]] = {}
            for oid, changes in _history_matches(graph, path).items():
                pos = position.get(oid)
                if oid == self.stop.original:
                    relation = "current_local"
                elif pos is not None:
                    relation = "earlier_local" if pos < here else "later_local"
                elif oid in upstream:
                    relation = "upstream"
                else:
                    continue
                buckets.setdefault(relation, []).append((changes[0][0], oid, changes[:4]))
            # Keep both an owning action and a related caller/test when both exist.
            ranked = []
            for relation in ("upstream", "earlier_local", "later_local", "current_local"):
                rows = sorted(buckets.get(relation, ()), key=lambda row: -row[0])
                if rows:
                    ranked.append((relation, *rows[0][1:]))
                    companion = next((row for row in rows[1:] if row[0] < 7), None)
                    if companion is not None:
                        ranked.append((relation, *companion[1:]))
            choices[fid] = iter(ranked)

        facts: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        size = 0
        while choices:
            for fid, queue in list(choices.items()):
                pick = next(queue, None)
                if pick is None:
                    del choices[fid]
                    continue
                relation, oid, ranked_changes = pick
                row = actions[oid]
                selected_changes = [_history_change(rank, change) for rank, change in ranked_changes]
                facts_for_action = {
                    "oid": oid,
                    "relation": relation,
                    "subject": row["subject"],
                    "parents": row["parents"],
                    "changes": selected_changes,
                }
                ref = "history-" + digest([dossier["id"], facts_for_action])[:20]
                if ref not in seen:
                    cost = len(ref) + len(canonical(facts_for_action)) + 4
                    if len(seen) >= _HISTORY_FACTS or size + cost > _HISTORY_BYTES:
                        continue
                    seen.add(ref)
                    size += cost
                facts.setdefault(fid, {})[ref] = facts_for_action
                for change in selected_changes:
                    for name in (change["path"], change.get("renamed_from")):
                        if name is None:
                            continue
                        literal = os.fsencode(name)
                        read_id = path_id(literal)
                        self._history_paths[read_id] = literal
                        self._authorize_history(fid, read_id, oid, row["parents"][:1])
        if plan.pure_reorder:
            self._reorder_facts(dossier, scopes, facts, position, here)
        return facts

    def _reorder_facts(
        self,
        dossier: dict[str, Any],
        scopes: Sequence[str],
        facts: dict[str, dict[str, Any]],
        position: Mapping[str, int],
        here: int,
    ) -> None:
        from .rebase_verify import reorder_final_writers, reorder_tip_paths

        plan = self.stop.plan
        fids = {self.paths[fid]: fid for fid in scopes if fid not in self.opaque}
        by_writer: dict[str, list[bytes]] = {}
        for path, writer in reorder_final_writers(self.stop.work, plan, fids).items():
            if position[writer] >= here:
                by_writer.setdefault(writer, []).append(path)
        owners = {
            path: writer
            for writer, paths in by_writer.items()
            for path in reorder_tip_paths(self.stop.work, plan, writer, paths)
        }
        endpoint = tree_entries(self.stop.work, plan.source, sorted(owners))
        for path in sorted(owners):
            fid, writer = fids[path], owners[path]
            stage = endpoint.get(path)
            if position[writer] > here:
                self.reorder_owners[fid] = writer
            projection = {
                "file_id": fid,
                "source_tip": plan.source,
                "source_entry": {"oid": stage.oid, "mode": stage.mode} if stage else None,
                "final_writer": writer,
                "last_later_writer": self.reorder_owners.get(fid),
            }
            ref = "reorder-tip-" + digest([dossier["id"], projection])[:20]
            facts.setdefault(fid, {})[ref] = projection
            if stage and stage.mode in REGULAR:
                self._tree_blob_refs.setdefault(stage.oid, set()).add((fid, plan.source))

    def _authorize_history(self, owner: str, fid: str, oid: str, parents: Sequence[str]) -> None:
        for commit in (oid, *parents):
            self._history_commits.setdefault(commit, set()).add(owner)
            self._history_pairs.setdefault((fid, commit), set()).add(owner)

    def register_preimage(self, fid: str, data: bytes) -> str:
        """Bind an exact candidate snapshot without creating a Git object or rereading a mutable file."""
        if fid not in self.paths or fid in self.opaque or len(data) > MAX_SCOPED_BLOB:
            raise ProtocolError("candidate lookup is outside bounded authorized scope")
        oid = "candidate-" + hashlib.sha256(data).hexdigest()
        if self._preimage_refs.setdefault(fid, oid) != oid:
            raise ProtocolError("candidate evidence changed after the stop was pinned")
        self._preimages.setdefault(oid, data)
        self.blob_paths.setdefault(oid, set()).add(fid)
        return oid

    def _file_authorized(self, fid: str, oid: str, scope: set[str]) -> bool:
        return fid not in self.opaque and (
            (oid in self.commits and fid in self.paths and fid in scope)
            or bool(self._history_pairs.get((fid, oid), set()) & (scope - self.opaque))
        )

    def _scoped_files(self, value: Any, scope: set[str]) -> list[str]:
        choices = strings(value, 4, 128, minimum=1)
        if any(fid not in self._history_paths and (fid not in scope or fid not in self.paths) for fid in choices):
            raise ProtocolError("lookup cited an unauthorized file")
        if self.opaque.intersection(choices):
            raise ProtocolError("raw lookups on the encoded catalog are not authorized")
        return choices

    def _commit(self, oid: Any, scope: set[str], files: Sequence[str] = ()) -> str:
        oid = string(oid, 64)
        if not _OID.fullmatch(oid):
            raise ProtocolError("lookup requires an authorized pinned commit OID and file scope")
        if files:
            if all(self._file_authorized(fid, oid, scope) for fid in files):
                return oid
        elif oid in self.commits or self._history_commits.get(oid, set()) & (scope - self.opaque):
            return oid
        raise ProtocolError("lookup requires an authorized pinned commit OID and file scope")

    def _tree_files(self, oid: str, files: Sequence[str]) -> dict[str, Stage]:
        paths = [self.paths[fid] if fid in self.paths else self._history_paths[fid] for fid in files]
        found = tree_entries(self.stop.work, oid, paths)
        return {fid: found[path] for fid, path in zip(files, paths, strict=True) if path in found}

    def _blob_ref(self, raw: Any, scope: set[str]) -> str:
        oid = string(raw, len("candidate-") + 64)
        if not (
            self.blob_paths.get(oid, set()) & (scope - self.opaque)
            or any(self._file_authorized(fid, commit, scope) for fid, commit in self._tree_blob_refs.get(oid, ()))
        ):
            raise ProtocolError("blob lookup is outside authorized scope")
        return oid

    def _text(self, oid: str) -> str:
        previous = self._texts.pop(oid, None)
        if previous is not None:
            self._texts[oid] = previous
            return previous
        preimage = self._preimages.get(oid)
        text = as_text(preimage if preimage is not None else _read_blob(self.stop.work, oid))
        if len(self._texts) == _MAX_CACHED_TEXTS:
            del self._texts[next(iter(self._texts))]
        self._texts[oid] = text
        return text

    def _line_context(self, oid: str, request: dict[str, Any]) -> dict[str, Any]:
        start, end = request["start"], request["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= start + _MAX_LOOKUP_LINES:
            raise ProtocolError("blob lookup requires a bounded line interval")
        text = self._text(oid)
        first = last = _line_offset(text, start)
        if first == len(text):
            raise ProtocolError("blob lookup interval starts beyond the end of the file")
        actual_end = start
        while actual_end < end and last < len(text):
            last = text.find("\n", last) + 1 or len(text)
            actual_end += 1
        if last - first > MAX_LOOKUP:
            raise EvidenceLimit("lookup result exceeds the evidence budget; request a narrower interval")
        return {"lines": text[first:last], "end": actual_end}

    def lookup(self, request: Any, scope: set[str]) -> dict[str, Any]:
        if not isinstance(request, dict) or len(request) > 5:
            raise ProtocolError("lookup must be a bounded object")
        for name, value in request.items():
            string(name, 20)
            if name == "files":
                strings(value, 4, 128, minimum=1)
            elif type(value) is int:
                if not 0 <= value <= MAX_SCOPED_BLOB:
                    raise ProtocolError("lookup offset is outside the evidence budget")
            else:
                string(value, 128)
        request = {name: value.copy() if name == "files" else value for name, value in request.items()}
        op = request.get("op")
        key = "lookup-" + digest([request, sorted(scope), sorted(self.opaque)])[:20]
        if key in self._lookup_cache:
            return self._lookup_cache[key]
        new_refs: list[tuple[str, str, str]] = []
        if op == "read_blob":
            fields(request, {"op", "oid", "start", "end"})
            result: Any = self._line_context(self._blob_ref(request["oid"], scope), request)
        elif op == "read_lines":
            fields(request, {"op", "commit", "file_id", "start", "end"})
            (fid,) = self._scoped_files([request["file_id"]], scope)
            commit = self._commit(request["commit"], scope, [fid])
            stage = self._tree_files(commit, [fid]).get(fid)
            if stage is None or stage.mode not in REGULAR:
                raise ProtocolError("pinned path does not contain a regular blob")
            result = {"oid": stage.oid, **self._line_context(stage.oid, request)}
            new_refs.append((stage.oid, fid, commit))
        elif op == "find_symbol":
            direct = "oid" in request
            fields(request, {"op", "oid", "symbol"} if direct else {"op", "commit", "files", "symbol"}, {"start"})
            symbol = string(request["symbol"], 120)
            if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$.:-]*", symbol):
                raise ProtocolError("symbol lookup needs a literal identifier")
            start = request.get("start", 0)
            if type(start) is not int:
                raise ProtocolError("symbol lookup requires a numeric line offset")
            pattern = re.compile(r"(?<![\w$])" + re.escape(symbol) + r"(?![\w$])")
            if direct:
                oid = self._blob_ref(request["oid"], scope)
                result = {"oid": oid, **_symbol_matches(self._text(oid), pattern, start, MAX_LOOKUP - 2000)}
            else:
                files = self._scoped_files(request["files"], scope)
                commit = self._commit(request["commit"], scope, files)
                stages = self._tree_files(commit, files)
                budget = (MAX_LOOKUP - 2000) // len(files)
                result = []
                for fid, stage in stages.items():
                    if stage.mode in REGULAR:
                        result.append(
                            {
                                "file_id": fid,
                                "oid": stage.oid,
                                **_symbol_matches(self._text(stage.oid), pattern, start, budget),
                            }
                        )
                        new_refs.append((stage.oid, fid, commit))
        elif op == "diff":
            fields(request, {"op", "files", "old", "new"}, {"context"})
            context = request.get("context", 3)
            if type(context) is not int or not 0 <= context <= 3:
                raise ProtocolError("diff context must be between zero and three lines")
            files = self._scoped_files(request["files"], scope)
            old, new = (self._commit(request[name], scope, files) for name in ("old", "new"))
            for commit in (old, new):
                for fid, stage in self._tree_files(commit, files).items():
                    if stage.mode not in REGULAR:
                        raise ProtocolError("diff evidence is not bounded regular text")
                    new_refs.append((stage.oid, fid, commit))
            oids = {oid for oid, _, _ in new_refs}
            sizes = object_sizes(self.stop.work, "blob", sorted(oids))
            if any(size > MAX_SCOPED_BLOB for size in sizes.values()):
                raise ProtocolError("diff evidence is not bounded regular text")
            raw = read_git(
                self.stop.work,
                [
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--no-renames",
                    "--no-color",
                    "--no-relative",
                    f"--unified={context}",
                    "-O/dev/null",
                    old,
                    new,
                    "--",
                    *(os.fsdecode(self.paths[fid] if fid in self.paths else self._history_paths[fid]) for fid in files),
                ],
            )
            result = {"diff": as_text(raw), "blobs": sorted(oids)}
        elif op == "commit":
            fields(request, {"op", "oid"})
            result = _commit_info(self.stop.work, self._commit(request["oid"], scope))
        else:
            raise ProtocolError("unsupported read-only lookup operation")
        row = {"id": key, "request": request, "result": result}
        if len(canonical(row)) > MAX_LOOKUP:
            raise EvidenceLimit("lookup result exceeds the evidence budget; request a narrower interval or symbol")
        for oid, fid, commit in new_refs:
            self._tree_blob_refs.setdefault(oid, set()).add((fid, commit))
        self._lookup_cache[key] = row
        return row


@dataclass(frozen=True, slots=True)
class Family:
    key: str
    name: str
    members: tuple[str, ...]
    scope: tuple[str, ...]
    questions: tuple[dict[str, Any], ...]
    facts: dict[str, Any]
    dependencies: dict[str, str]
    records: tuple[str, ...] = ()
    hint: str | None = None

    def wire(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "contract": self.name,
            "members": self.members,
            "scope": self.scope,
            "questions": self.questions,
            "evidence_refs": sorted(self.facts),
            "record_keys": self.records,
            **({"cluster_hint": self.hint} if self.hint else {}),
        }

    def saved(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "members": self.members,
            "scope": self.scope,
            "questions": self.questions,
            "facts": self.facts,
            "dependencies": self.dependencies,
            "records": self.records,
            "hint": self.hint,
        }

    @classmethod
    def restore(cls, value: Mapping[str, Any]) -> Family:
        return cls(
            value["key"],
            value["name"],
            tuple(value["members"]),
            tuple(value["scope"]),
            tuple(value["questions"]),
            value["facts"],
            value["dependencies"],
            tuple(value["records"]),
            value["hint"],
        )


class Ledger:
    """Every numbered entry is immutable and fsynced before changes may be staged."""

    def __init__(self, state_dir: Path) -> None:
        self.directory = state_dir / "model-ledger"
        self.entries = [json.loads(path.read_text()) for path in sorted(self.directory.glob("[0-9]*.json"))]
        for revision, entry in enumerate(self.entries, 1):
            if entry.get("revision") != revision:
                raise LgitError("rebase decision ledger has a missing or invalid revision")

    @property
    def revision(self) -> int:
        return len(self.entries)

    def append(self, entry: dict[str, Any]) -> None:
        self.directory.mkdir(exist_ok=True)
        record = {"revision": self.revision + 1, **entry}
        write_json(self.directory / f"{self.revision + 1:08}.json", record)
        self.entries.append(record)

    def latest(self, identity: str) -> dict[str, Any] | None:
        return next((entry for entry in reversed(self.entries) if entry["identity"] == identity), None)

    def rules(self) -> list[dict[str, Any]]:
        rules: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            for rule in entry.get("rules", ()):
                rules[rule["key"]] = rule
        return list(rules.values())

    def watcher_rules(self) -> list[dict[str, Any]]:
        """Replacing edit guidance cannot silently retire an accepted predicate."""
        retained: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            for rule in entry.get("rules", ()):
                if rule["watchers"]:
                    binding = canonical(
                        [rule["original"], rule["scope"], rule["paths"], rule["watchers"], rule.get("endpoint_entries")]
                    )
                    retained.setdefault(binding, rule)
        return list(retained.values())


def _history_rows(work: Path, oids: list[str]) -> tuple[dict[str, Any], list[tuple[dict[str, Any], str, str]]]:
    actions: dict[str, Any] = {}
    changed_blobs: list[tuple[dict[str, Any], str, str]] = []
    if not oids:
        return actions, changed_blobs
    raw = read_git(
        work,
        [
            "log",
            "--no-walk=unsorted",
            "--stdin",
            "--format=%H%x00%P%x00%s",
            "--no-notes",
            "--no-decorate",
            "--no-show-signature",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-merges=first-parent",
            "--root",
            "--raw",
            "--no-abbrev",
            "--ignore-submodules=none",
            "-O/dev/null",
            "-r",
            "-z",
            "--no-renames",
            "-M100%",
        ],
        data=("\n".join(oids) + "\n").encode("ascii"),
    )
    tokens = iter(raw.split(b"\0"))
    current: dict[str, Any] | None = None
    for token in tokens:
        token = token.lstrip(b"\n")
        if not token:
            continue
        if not token.startswith(b":"):
            oid = token.decode("ascii")
            current = {
                "parents": next(tokens).decode("ascii").split(),
                "subject": next(tokens)[:240].decode("utf-8", "replace"),
                "changes": [],
            }
            actions[oid] = current
            continue
        assert current is not None
        old_mode, new_mode, old_oid, new_oid, kind = token[1:].split()
        old_path = next(tokens)
        renamed = kind.startswith(b"R")
        path = next(tokens) if renamed else old_path
        if not safe_path(path) or (renamed and not safe_path(old_path)):
            continue
        change = {"path": os.fsdecode(path), "kind": kind[:1].decode("ascii")}
        if renamed:
            change["renamed_from"] = os.fsdecode(old_path)
        current["changes"].append(change)
        old = old_oid.decode("ascii") if old_mode.decode("ascii") in REGULAR else ""
        new = new_oid.decode("ascii") if new_mode.decode("ascii") in REGULAR else ""
        if old or new:
            changed_blobs.append((change, old, new))
    if actions.keys() != set(oids):
        raise GitError("pinned history output did not match the rebase graph")
    return actions, changed_blobs


def _history_symbols(work: Path, changes: list[tuple[dict[str, Any], str, str]]) -> None:
    oids = list(dict.fromkeys(oid for _, old, new in changes for oid in (old, new) if oid))
    # Hints are best effort: a partial clone may lack blobs that replay never reads.
    present = present_objects(work, oids)
    sizes = object_sizes(work, "blob", (oid for oid in oids if oid in present))
    sampled = []
    remaining = _INDEX_SAMPLE_BYTES
    # Small blobs throughout the graph can contribute, not just an initial commit window.
    for oid in sorted(sizes, key=sizes.__getitem__):
        size = sizes[oid]
        if size > min(remaining, _INDEX_BLOB_BYTES):
            break
        if size:
            sampled.append(oid)
            remaining -= size
    symbols = {}
    for oid, blob in read_objects(work, "blob", sampled).items():
        if b"\0" not in blob:
            symbols[oid] = tuple(dict.fromkeys(match[0].decode("ascii") for match in _SYMBOL.finditer(blob)))
    for change, old, new in changes:
        before, after = symbols.get(old, ()), symbols.get(new, ())
        different = set(before) ^ set(after)
        names = dict.fromkeys((*after, *before))
        hints = [name for name in names if name in different][:12]
        hints.extend(name for name in names if name not in different and len(hints) < 12)
        if hints:
            change["symbols"] = hints


def _path_stem(path: str) -> str:
    name = path.rpartition("/")[2].partition(".")[0].casefold()
    return name.removeprefix("test_").removesuffix("_test")


def _history_index(stop: Stop) -> dict[str, Any]:
    plan = stop.plan
    local = dict.fromkeys((*plan.commits, *plan.order))
    if not all(_OID.fullmatch(oid) for oid in (*local, plan.source, plan.cut, plan.target)):
        raise LgitError("invalid pinned rebase graph")
    upstream = (
        read_git(stop.work, ["rev-list", "--reverse", "--topo-order", plan.target, f"^{plan.cut}", "--"])
        .decode("ascii")
        .splitlines()
        if plan.cut != plan.target
        else []
    )
    actions, blobs = _history_rows(stop.work, list(local | dict.fromkeys(upstream)))
    _history_symbols(stop.work, blobs)
    by_path: dict[str, list[str]] = {}
    by_stem: dict[str, list[str]] = {}
    by_symbol: dict[str, list[str]] = {}
    renames: dict[str, dict[str, None]] = {}
    for oid, row in actions.items():
        paths = set()
        symbols = set()
        for change in row["changes"]:
            path = change["path"]
            paths.add(path)
            symbols.update(change.get("symbols", ()))
            if (old := change.get("renamed_from")) is not None:
                paths.add(old)
                renames.setdefault(path, {})[old] = None
                renames.setdefault(old, {})[path] = None
        for path in sorted(paths):
            by_path.setdefault(path, []).append(oid)
        for stem in sorted({_path_stem(path) for path in paths} - {""}):
            by_stem.setdefault(stem, []).append(oid)
        for symbol in sorted(symbols):
            by_symbol.setdefault(symbol, []).append(oid)
    return {
        "actions": actions,
        "upstream": upstream,
        "by_path": by_path,
        "by_stem": by_stem,
        "by_symbol": by_symbol,
        "renames": renames,
    }


def _history_matches(graph: dict[str, Any], path: str) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    by_path, by_symbol = graph["by_path"], graph["by_symbol"]
    aliases = [path]
    for alias in aliases:
        for related in graph["renames"].get(alias, ()):
            if related not in aliases and len(aliases) < 8:
                aliases.append(related)
    direct = dict.fromkeys(oid for alias in aliases for oid in by_path.get(alias, ()))
    symbols = set()
    for oid in direct:
        for change in graph["actions"][oid]["changes"]:
            if change["path"] in aliases or change.get("renamed_from") in aliases:
                symbols.update(change.get("symbols", ()))
    # Common identifiers and filenames are not specific evidence of related intent.
    supported = {
        symbol
        for symbol in sorted(symbols, key=lambda name: (len(by_symbol[name]), name))[:24]
        if len(by_symbol[symbol]) <= 64
    }
    stems = {_path_stem(name) for name in aliases} - {""}
    candidates = (
        direct
        | dict.fromkeys(oid for symbol in sorted(supported) for oid in by_symbol[symbol])
        | dict.fromkeys(
            oid
            for stem in sorted(stems)
            if len(graph["by_stem"].get(stem, ())) <= 64
            for oid in graph["by_stem"].get(stem, ())
        )
    )
    matches = {}
    for oid in candidates:
        ranked = []
        for change in graph["actions"][oid]["changes"]:
            name, old = change["path"], change.get("renamed_from")
            shared = supported.intersection(change.get("symbols", ()))
            if name == path or old == path:
                rank = 8
            elif name in aliases or old in aliases:
                rank = 7
            elif shared:
                rank = 5 + min(1, len(shared) - 1)
            elif _path_stem(name) in stems and len(graph["by_stem"].get(_path_stem(name), ())) <= 64:
                rank = 3
            else:
                continue
            ranked.append((rank, change))
        if ranked:
            matches[oid] = sorted(ranked, key=lambda row: -row[0])
    return matches


def _history_change(rank: int, change: dict[str, Any]) -> dict[str, Any]:
    clue = {8: "same_path", 7: "rename_chain", 6: "shared_symbol", 5: "shared_symbol", 3: "related_name"}[rank]
    old = change.get("renamed_from")
    return {
        **change,
        "file_id": path_id(os.fsencode(change["path"])),
        "clue": clue,
        **({"renamed_from_file_id": path_id(os.fsencode(old))} if old is not None else {}),
    }


@lru_cache(maxsize=1)
def _dossier_index(state_dir: Path, index_digest: str) -> dict[str, Any]:
    index = json.loads((state_dir / "rebase-dossier-index.json").read_text())
    if digest(index) != index_digest:
        raise LgitError("rebase dossier history index does not match the transaction")
    return index


def _live_dossier(stop: Stop, intent: str, filename: Path) -> dict[str, Any]:
    live = stop.live
    assert live is not None
    if filename.is_file():
        data = json.loads(filename.read_text())
        if data.get("operation_pins") != live.pins:
            raise LgitError("resolution dossier does not match the frozen Git operation")
        return data
    data = {
        "schema": _PROTOCOL,
        "operation": live.kind,
        "operation_pins": live.pins,
        "pins": {"head": live.head, "source": live.source, "incoming": list(live.incoming), "bases": list(live.bases)},
        "authorized_intent": intent,
        "action_index": [],
        "lookup_policy": "Read-only frozen index or pinned Git objects and literal approved paths; one additional round.",
        "invariants": ["Use exact indexed conflict stages", "Leave operation continuation to the user"],
    }
    data["id"] = digest(data)
    write_json(filename, data)
    return data


def _dossier(stop: Stop, intent: str) -> dict[str, Any]:
    filename = stop.state_dir / "rebase-dossier.json"
    if stop.live:
        return _live_dossier(stop, intent, filename)
    excluded = set(stop.plan.merges) if not stop.plan.preserve_merges else set()
    order = stop.plan.order or tuple(oid for oid in stop.plan.commits if oid not in excluded)
    pins = {"source": stop.plan.source, "cut": stop.plan.cut, "target": stop.plan.target}
    ordered_digest = digest(order)
    if filename.is_file():
        existing = json.loads(filename.read_text())
        if existing["pins"] != pins or existing["ordered_actions_digest"] != ordered_digest:
            raise LgitError("rebase dossier pins or replay order differ from the transaction")
        if "index_digest" not in existing:
            raise LgitError("rebase dossier lacks its pinned history index")
        return existing
    index = _history_index(stop)
    actions = index["actions"]
    data = {
        "schema": _PROTOCOL,
        "pins": pins,
        "authorized_intent": intent,
        "preserve_merges": stop.plan.preserve_merges,
        "pure_reorder": stop.plan.pure_reorder,
        "action_count": len(order),
        "upstream_action_count": len(index["upstream"]),
        "ordered_actions_digest": ordered_digest,
        "index_digest": digest(index),
        "action_index_excerpt": [
            {"oid": oid, "subject": actions[oid]["subject"]} for oid in dict.fromkeys((*order[:2], *order[-2:]))
        ],
        "action_index": list(order),
        "merge_actions": list(stop.plan.merges[:128]),
        "lookup_policy": "Read-only pinned commit/blob OIDs and literal approved file IDs; one additional round.",
        "invariants": ["Preserve evidenced work and required history ownership", "No execution or arbitrary writes"],
    }
    data["id"] = digest(data)
    write_json(stop.state_dir / "rebase-dossier-index.json", index)
    write_json(filename, data)
    return data


_WATCH_FIELDS = {
    "contains": {"file_id", "op", "text"},
    "absent": {"file_id", "op", "text"},
    "count": {"file_id", "op", "text", "count"},
    "present": {"file_id", "op"},
    "missing": {"file_id", "op"},
}


def _watcher(value: Any, allowed: set[str], evidence: Evidence, order: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError("watcher must be an object")
    kind = value.get("op")
    timing = {"from_action", "through_action"}
    required = _WATCH_FIELDS.get(kind) if isinstance(kind, str) else None
    if required is None:
        raise ProtocolError("watcher op must be contains, absent, count, present or missing")
    if not required <= value.keys() or value.keys() - required - timing:
        shape = ", ".join(sorted(required))
        hint = "; use contains or absent for a snippet" if "text" not in required else ""
        raise ProtocolError(f"a {kind} watcher takes exactly {shape} and optional from_action/through_action{hint}")
    if "text" in required:
        string(value["text"], 1024)
    if kind == "count" and (type(value["count"]) is not int or not 0 <= value["count"] <= 100):
        raise ProtocolError("watcher count outside bounds")
    fid = string(value["file_id"], 128)
    if fid not in allowed:
        raise ProtocolError("watcher path is outside the ruling scope")
    if timing & value.keys():
        anchor = evidence.stop.original
        future = {row["oid"] for row in evidence.future.get(fid, ())}
        for field in timing & value.keys():
            if string(value[field], 64) not in (future | {anchor}):
                raise ProtocolError("watcher timing is not a known scoped old action")
        first, last = value.get("from_action", anchor), value.get("through_action")
        if first not in order or (last is not None and (last not in order or order.index(last) < order.index(first))):
            raise ProtocolError("watcher action interval is not ordered")
    return value


def _native_choices(choices: Any, family: Family, stop: Stop) -> list[dict[str, Any]]:
    if not isinstance(choices, list) or len(choices) > len(family.members) or (choices and family.records):
        raise ProtocolError("invalid ruling choices")
    chosen_files = set()
    for choice in choices:
        item = fields(choice, {"file_id", "op"}, {"stage"})
        fid = string(item["file_id"], 128)
        if fid not in family.members or fid in chosen_files:
            raise ProtocolError("choice path is unauthorized or duplicated")
        chosen_files.add(fid)
        conflict = next((c for c in stop.conflicts if path_id(c.path) == fid), None)
        if item["op"] == "take_stage":
            stage_no = item.get("stage")
            if type(stage_no) is not int or not 1 <= stage_no <= 3:
                raise ProtocolError("invalid chosen stage")
            if conflict is None or (conflict.base, conflict.current, conflict.incoming)[stage_no - 1] is None:
                raise ProtocolError("chosen stage is absent")
        elif item["op"] != "delete" or "stage" in item:
            raise ProtocolError("invalid ruling choice operation")
        elif conflict is None or (conflict.current is not None and conflict.incoming is not None):
            raise ProtocolError("deletion was not an alternative in the three-way evidence")
    return choices


type _Choices = Callable[[Any, Family], list[dict[str, Any]]]


def _ruling(
    raw: Any,
    family: Family,
    evidence: Evidence,
    lookup_ids: set[str],
    stop: Stop,
    revision: int,
    validate_choices: _Choices | None = None,
    offered: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    value = fields(
        raw,
        {"key", "status", "decision", "required", "forbidden", "scope", "evidence_refs", "watchers"},
        {"choices", "record_choices", "reorder_restore"},
    )
    scope = set(referenced(value["scope"], set(family.scope)))
    if not set(family.members) <= scope:
        raise ProtocolError("ruling omits unresolved member paths")
    decision = string(value["decision"], 2000)
    required = strings(value["required"], 12, 500)
    forbidden = strings(value["forbidden"], 12, 500)
    refs = referenced(value["evidence_refs"], family.facts.keys() | lookup_ids)
    watchers = value["watchers"]
    if not isinstance(watchers, list):
        raise ProtocolError("expected a list of scoped deterministic watchers for the ruling")
    order = stop.plan.order or stop.plan.commits
    # A predicate may observe a frozen clean sibling without authorizing an
    # edit there. History-only evidence and other families remain out of scope.
    observable = scope | (evidence.siblings.keys() & set(family.scope))
    # A contract shared by several files does not share a single file's budget.
    limit = min(len(observable) * _WATCHES_PER_PATH, _MAX_FAMILY_WATCHES)
    if not (0 if family.records else 1) <= len(watchers) <= limit:
        raise ProtocolError(f"watchers: use at most {_WATCHES_PER_PATH} per file and {limit} in this family")
    checked = []
    for index, item in enumerate(watchers):
        try:
            checked.append(_watcher(item, observable, evidence, order))
        except ProtocolError as exc:
            raise ProtocolError(f"watchers[{index}]: {exc}") from None
    watchers = checked
    counts: dict[str, int] = {}
    for watcher in watchers:
        fid = watcher["file_id"]
        counts[fid] = counts.get(fid, 0) + 1
        if counts[fid] > _WATCHES_PER_PATH:
            raise ProtocolError(f"watchers: choose at most {_WATCHES_PER_PATH} independent predicates per file")
    if len({canonical(item) for item in watchers}) != len(watchers):
        raise ProtocolError("duplicate watchers")
    raw_choices = value.get("choices", {} if validate_choices else [])
    choices = validate_choices(raw_choices, family) if validate_choices else _native_choices(raw_choices, family, stop)
    records = value.get("record_choices", {})
    if (
        not isinstance(records, dict)
        or set(records) != set(family.records)
        or any(side not in ("base", "current", "incoming") for side in records.values())
    ):
        raise ProtocolError("normalized record choices do not match the exact collision keys")
    restore = value.get("reorder_restore", offered if offered is not None else [])
    if not isinstance(restore, list) or len(restore) > len(scope) or (restore and not stop.plan.pure_reorder):
        raise ProtocolError("invalid pure-reorder restoration authorization")
    selected_endpoint = {
        choice["file_id"]
        for choice in choices
        if stop.phase == "checkpoint" and choice.get("projection") == "reorder_tip"
    }
    deferred = []
    for entry in restore:
        fields(entry, {"file_id", "owner"})
        fid, owner = string(entry["file_id"], 128), string(entry["owner"], 64)
        if fid in scope and owner == stop.original and fid in selected_endpoint:
            # The validated checkpoint choice already applies at this owner.
            # It must not create a restoration grant for any subsequent action.
            continue
        if fid not in scope:
            raise ProtocolError("reorder_restore may only name file IDs in this ruling's scope")
        eligible = evidence.reorder_owners.get(fid)
        if owner != eligible:
            raise ProtocolError(
                f"reorder_restore for {fid} must name its last later writer {eligible}"
                if eligible
                else f"reorder_restore: {fid} has no later writer after this action; omit it"
            )
        deferred.append(entry)
    if len({(entry["file_id"], entry["owner"]) for entry in restore}) != len(restore):
        raise ProtocolError("duplicate reorder restoration authorization")
    return {
        "id": f"{family.key}:{revision}",
        "key": family.key,
        "contract": family.name,
        "original": stop.original,
        "phase": stop.phase,
        "decision": decision,
        "required": required,
        "forbidden": forbidden,
        "evidence_refs": refs,
        "scope": sorted(scope),
        "paths": {fid: encode_path(evidence.paths[fid]) for fid in sorted(scope | {w["file_id"] for w in watchers})},
        "watchers": watchers,
        "choices": choices,
        "record_choices": records,
        "reorder_restore": deferred,
        "dependencies": family.dependencies,
    }


_OUTCOME_FIELDS = {
    "rule": (
        {"key", "status", "decision", "required", "forbidden", "scope", "evidence_refs", "watchers"},
        {"choices", "record_choices", "reorder_restore"},
    ),
    "lookup": ({"key", "status", "lookup"}, set()),
    "need_user": ({"key", "status", "question"}, set()),
}


def _outcomes(value: Any, families: Mapping[str, Family], dossier_id: str, revision: int) -> list[dict[str, Any]]:
    """Validate the reply envelope; every message names the expected shape, never the model's text."""
    try:
        result = fields(value, {"dossier_id", "ledger_revision", "outcomes"})
    except ProtocolError:
        raise ProtocolError("reply must be one object with exactly dossier_id, ledger_revision and outcomes") from None
    if (
        result["dossier_id"] != dossier_id
        or type(result["ledger_revision"]) is not int
        or result["ledger_revision"] != revision
    ):
        raise ProtocolError("echo the request's dossier_id and ledger_revision exactly")
    outcomes = result["outcomes"]
    expected = "outcomes must hold exactly one object per family key: " + ", ".join(families)
    if not isinstance(outcomes, list) or len(outcomes) != len(families):
        raise ProtocolError(expected)
    seen = set()
    for index, outcome in enumerate(outcomes):
        status = outcome.get("status") if isinstance(outcome, dict) else None
        if not isinstance(status, str) or status not in _OUTCOME_FIELDS:
            raise ProtocolError(f"outcomes[{index}].status must be rule, lookup or need_user")
        required, optional = _OUTCOME_FIELDS[status]
        try:
            fields(outcome, required, optional)
        except ProtocolError:
            shape = ", ".join(sorted(required)) + (f" (optional {', '.join(sorted(optional))})" if optional else "")
            raise ProtocolError(
                f"outcomes[{index}]: a {status} outcome takes exactly {shape}; watcher timing goes inside each watcher"
            ) from None
        key = string(outcome["key"], 128)
        if key not in families or key in seen:
            raise ProtocolError(expected)
        seen.add(key)
        if status == "need_user":
            string(outcome["question"], 1000)
    return outcomes


async def _model_response(
    config: CommitConfig,
    role: str,
    payload: str,
    *,
    prefix: str = "",
    validate_cached: Callable[[Any], bool] | None = None,
) -> api.OneShotResponse:
    confirming = role == "endpoint"
    family = "rebase-oracle" if confirming else f"rebase-{role}"
    override = Path(config.prompts_dir).expanduser() if config.prompts_dir else None
    prompt_family = "rebase-endpoint" if confirming else family
    prompt = render_rebase_prompt(prompt_family, payload, prompts_dir=override)
    model = config.effective_rebase_worker_model if role == "worker" else config.effective_rebase_oracle_model
    timeout = 45 if role == "worker" else 120

    def validate(response: api.OneShotResponse) -> bool:
        return validate_cached is not None and validate_cached(response.output)

    spec = api.OneShotSpec(
        operation=family,
        model=model,
        prompt_family=prompt_family,
        system_prompt=prompt.system,
        user_prefix=prefix,
        user_prompt=prompt.user,
        tool_name=f"rebase_{role}_v{_PROTOCOL}",
        timeout_secs=timeout,
        strict_json=True,
        cacheable=validate_cached is not None,
        cache_validator=validate,
    )
    try:
        async with asyncio.timeout(min(timeout, max(1, config.request_timeout_secs))):
            response = await api.run_oneshot(config, spec)
    except (LgitError, httpx.HTTPError, TimeoutError, ValueError, TypeError) as exc:
        # Provider exception strings can contain secrets or arbitrary terminal controls.
        raise ProtocolError(f"{family} transport failed ({type(exc).__name__})") from exc
    return response


async def model_request(
    config: CommitConfig,
    role: str,
    request: dict[str, Any],
    *,
    prefix: str = "",
    validate_cached: Callable[[Any], bool] | None = None,
) -> Any:
    response = await _model_response(config, role, canonical(request), prefix=prefix, validate_cached=validate_cached)
    return response.output


def saved_question(entry: dict[str, Any]) -> str:
    return "Rebase needs user input: " + "; ".join(repr(item["question"]) for item in entry["questions"])


def _endpoint_outcome(
    answer: Any, family: Family, entries: Mapping[str, dict[str, str] | None], owner: str
) -> dict[str, Any]:
    if isinstance(answer, dict) and answer.get("confirm") is False and set(answer) == {"confirm", "question"}:
        return {"key": family.key, "status": "need_user", "question": string(answer["question"], 1000)}
    if not isinstance(answer, dict) or answer.get("confirm") is not True or set(answer) != {"confirm"}:
        raise ProtocolError('Return only {"confirm":true} or {"confirm":false,"question":"…"} for this exact proposal')
    return {
        "key": family.key,
        "status": "rule",
        "decision": "The oracle confirmed the proposed exact endpoint entries at their last writer.",
        "required": [],
        "forbidden": [],
        "scope": list(entries),
        "evidence_refs": ["checkpoint-contract"],
        "watchers": [
            {"file_id": fid, "op": "present" if entry else "missing", "from_action": owner}
            for fid, entry in entries.items()
        ],
        "choices": dict.fromkeys(entries, "reorder_tip"),
    }


async def adjudicate(
    stop: Stop,
    evidence: Evidence,
    ledger: Ledger,
    identity: str,
    families: Sequence[Family],
    config: CommitConfig,
    *,
    intent: str,
    previous: dict[str, Any] | None = None,
    validate_choices: _Choices | None = None,
    require_current: Callable[[], None] | None = None,
    accept_rules: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    endpoint_entries: dict[str, dict[str, str] | None] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve one stop's families together; persist choices or the full pending batch atomically."""
    if len({family.key for family in families}) != len(families) or len(families) > MAX_FILES:
        return [], "Rebase semantic batch exceeds the supported family budget"
    if require_current:
        try:
            require_current()
        except ProtocolError as exc:
            return [], f"Rebase oracle stopped: {exc}"
    dossier = _dossier(stop, intent)
    all_scope = sorted({fid for family in families for fid in family.scope})
    if endpoint_entries is None:
        history = evidence.hydrate(dossier, all_scope)
        families = [
            replace(
                family,
                facts=family.facts | {ref: fact for fid in family.scope for ref, fact in history.get(fid, {}).items()},
            )
            for family in families
        ]
    offers = {}
    if stop.phase == "replay" and stop.plan.pure_reorder:
        for family in families:
            options = [
                {"file_id": fid, "owner": owner}
                for fid in family.members
                if (owner := evidence.reorder_owners.get(fid))
                and owner in family.facts.get(f"api-crossing-{fid}", {}).get("actions", ())
            ]
            if options:
                offers[family.key] = options
    dataset = {family.key: family for family in families}
    scope_set = set(all_scope)
    prior = [
        rule
        for rule in ledger.rules()
        if set(rule["paths"]) & scope_set or (rule["original"] == stop.original and rule["phase"] == stop.phase)
    ][-12:]
    prior_ids = {rule["id"] for rule in prior}
    prefix = "Resolution Dossier (immutable application context):\n" + canonical(
        {key: value for key, value in dossier.items() if key != "action_index"}
    )
    request: dict[str, Any]
    if endpoint_entries is not None:
        if (
            len(families) != 1
            or set(families[0].members) != endpoint_entries.keys()
            or stop.phase != "checkpoint"
            or not stop.plan.pure_reorder
        ):
            raise ProtocolError("endpoint confirmation is not bound to a single pure-reorder checkpoint")
        family = families[0]
        # Object IDs already define every byte of this proposal. Earlier decisions
        # explain its ownership; an unbounded reread of the migration cannot change it.
        request = {
            "endpoint_confirmation": {"owner": stop.original, "entries": endpoint_entries},
            "authorized_context": intent,
            "current_action_and_parent_map": evidence.action,
            "accepted_rulings": [
                {"original": rule["original"], "decision": rule["decision"], "scope": rule["scope"]} for rule in prior
            ],
            "families": [{"key": family.key, "members": list(family.members)}],
            "evidence_delta": {
                fid: {key: family.facts[fid][key] for key in ("display_path", "projections", "oracle_choices")}
                for fid in family.members
            },
        }

    else:
        request = {
            "dossier_id": dossier["id"],
            "ledger_revision": ledger.revision,
            "accepted_rulings": prior,
            "authorized_context": intent,
            "current_action_and_parent_map": evidence.action,
            "previous_user_questions": previous["questions"] if previous else [],
            "evidence_delta": {ref: fact for family in families for ref, fact in family.facts.items()},
            "future_relevant_actions": {fid: evidence.future[fid] for fid in all_scope if fid in evidence.future},
            "families": [family.wire() for family in families],
            "scope": {
                fid: {"path_b64": encode_path(evidence.paths[fid]), "display_path": display(evidence.paths[fid])}
                for fid in all_scope
            },
            "allowed_commit_oids": sorted(evidence.commits),
        }
        if offers:
            request["proposed_deferrals"] = offers
            request["deferral_contract"] = (
                "A rule for these families approves the listed restoration at the exact later writer after the "
                "intervening checkpoints pass. Specify reorder_restore to replace that list, including [] to decline "
                "all automatic restorations. Bound pre-migration-only watchers through the earlier action."
            )

    def parse_answer(raw: Any, batch: Mapping[str, Family]) -> list[dict[str, Any]]:
        if endpoint_entries is not None:
            assert stop.original is not None
            return [_endpoint_outcome(raw, families[0], endpoint_entries, stop.original)]
        return _outcomes(raw, batch, dossier["id"], ledger.revision)

    if len(canonical(request)) + len(prefix) > MAX_ORACLE_INPUT:
        return [], "Rebase semantic evidence exceeds the bounded oracle packet; resolve in the private checkout"
    rules: dict[str, dict[str, Any]] = {}
    questions: list[dict[str, str]] = []
    lookup_refs: dict[str, set[str]] = {}
    lookup_facts: dict[str, dict[str, Any]] = {}
    corrected = False
    try:
        for round_no in range(2):

            def valid(output: Any, batch: dict[str, Family] = dataset) -> bool:
                try:
                    for outcome in parse_answer(output, batch):
                        if outcome["status"] != "rule":
                            return False
                        key = outcome["key"]
                        _ruling(
                            outcome,
                            batch[key],
                            evidence,
                            prior_ids | lookup_refs.get(key, set()),
                            stop,
                            ledger.revision + 1,
                            validate_choices,
                            offered=offers.get(key),
                        )
                    return True
                except ProtocolError:
                    return False

            while True:
                if require_current:
                    require_current()
                response = await model_request(
                    config,
                    "endpoint" if endpoint_entries is not None else "oracle",
                    request,
                    prefix=prefix,
                    validate_cached=valid,
                )
                if require_current:
                    require_current()
                try:
                    outcomes = parse_answer(response, dataset)
                    batch_rules = {}
                    for item in outcomes:
                        if item["status"] != "rule":
                            continue
                        key = item["key"]
                        try:
                            batch_rules[key] = _ruling(
                                item,
                                dataset[key],
                                evidence,
                                prior_ids | lookup_refs.get(key, set()),
                                stop,
                                ledger.revision + 1,
                                validate_choices,
                                offered=offers.get(key),
                            )
                        except ProtocolError as exc:
                            raise ProtocolError(f"{key}: {exc}") from None
                except ProtocolError as exc:
                    # Every validation message is controller-authored, so one
                    # correction cannot replay model text back as instructions.
                    if corrected:
                        raise
                    corrected = True
                    request["correction"] = str(exc)
                    if len(canonical(request)) + len(prefix) > MAX_ORACLE_INPUT:
                        raise ProtocolError("reply correction exceeds the oracle budget") from None
                else:
                    request.pop("correction", None)
                    if endpoint_entries is not None:
                        for confirmed in batch_rules.values():
                            confirmed["endpoint_entries"] = endpoint_entries
                    rules.update(batch_rules)
                    break
            pending_lookups = {}
            for item in outcomes:
                key = item["key"]
                family = dataset[key]
                if item["status"] == "rule":
                    continue
                if item["status"] == "need_user":
                    questions.append({"key": key, "question": item["question"]})
                elif round_no:
                    questions.append(
                        {
                            "key": key,
                            "question": f"What is intended for {family.name}? The scoped lookup budget is exhausted.",
                        }
                    )
                else:
                    try:
                        fact = evidence.lookup(item["lookup"], set(family.scope))
                    except (ProtocolError, LgitError) as exc:
                        pending_lookups[key] = {
                            "unavailable": str(exc) if isinstance(exc, ProtocolError) else "Git evidence unavailable"
                        }
                    else:
                        pending_lookups[key] = fact
                        lookup_refs.setdefault(key, set()).add(fact["id"])
                        lookup_facts[fact["id"]] = fact
            if not pending_lookups:
                break
            dataset = {key: dataset[key] for key in pending_lookups}
            request.update(
                families=[family.wire() for family in dataset.values()],
                requested_lookups=pending_lookups,
                provisional_same_stop_rulings=list(rules.values()),
            )
            if len(canonical(request)) + len(prefix) > MAX_ORACLE_INPUT:
                raise ProtocolError("additional scoped evidence exceeds the oracle budget")
    except ProtocolError as exc:
        return [], f"Rebase oracle stopped: {exc}"
    entry = {
        "identity": identity,
        "context": digest(intent),
        "original": stop.original,
        "families": [family.saved() for family in families],
        "rules": list(rules.values()) if not questions else [],
        "evidence_delta": lookup_facts,
        "questions": questions,
    }
    try:
        if not questions and accept_rules:
            await accept_rules(entry)
        if require_current:
            require_current()
    except ProtocolError as exc:
        return [], f"Rebase oracle stopped: {exc}"
    ledger.append(entry)
    if questions:
        return [], saved_question(entry)
    return list(rules.values()), None


def watcher_active(watch: dict[str, Any], original: str | None, positions: Mapping[str, int]) -> bool:
    """Applicability is exact when the ruling supplies explicit old-action boundaries."""
    if "from_action" not in watch and "through_action" not in watch:
        return True
    pos = positions.get(original, len(positions)) if original else len(positions)
    return (
        positions.get(watch.get("from_action", ""), 0)
        <= pos
        <= positions.get(watch.get("through_action", ""), len(positions))
    )


def watcher_ok(watch: dict[str, Any], present: bool, data: bytes | None) -> bool:
    op = watch["op"]
    if op == "present" or op == "missing":
        return present == (op == "present")
    if data is None or b"\0" in data:
        return False
    text = watch["text"].encode()
    if op == "contains":
        return text in data
    if op == "absent":
        return text not in data
    return data.count(text) == watch["count"]


def action_positions(state_dir: Path, rules: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Number old actions as the dossier's emitted action index, which bounded every watcher interval."""
    if not any("from_action" in watch or "through_action" in watch for rule in rules for watch in rule["watchers"]):
        return {}
    actions = json.loads((state_dir / "rebase-dossier.json").read_text())["action_index"]
    return {oid: i for i, oid in enumerate(actions)}


def proposed_entries(stop: Stop, resolutions: Iterable[Resolution]) -> tuple[dict[bytes, Stage], dict[str, bytes]]:
    """Observe proposed edits as index entries; unstored bytes are hashed, never written."""
    algorithm = "sha1" if len(stop.head) == 40 else "sha256"
    entries: dict[bytes, Stage] = {}
    contents: dict[str, bytes] = {}
    for edit in resolutions:
        if edit.mode is None:
            continue
        oid = edit.oid
        if edit.data is not None:
            oid = oid or store_bytes(edit.data, algorithm, None)
            contents[oid] = edit.data
        assert oid is not None
        entries[edit.path] = Stage(edit.mode, oid)
    return entries, contents


def watcher_failures(
    work: Path,
    state_dir: Path,
    rules: Sequence[dict[str, Any]],
    original: str | None,
    entries: Callable[[Sequence[bytes]], Mapping[bytes, Stage]],
    *,
    only: Set[bytes] | None = None,
    contents: Mapping[str, bytes] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any], bytes]]:
    """Return each active (rule, watcher, path) that the observed entries contradict.

    `entries` maps requested paths to their present entries; an omitted path is absent.
    `only` limits the check to those paths. A rule with confirmed endpoint entries requires
    that exact entry; any other watcher sees bounded regular-file text from `contents` or Git.
    """
    positions = action_positions(state_dir, rules)
    selected = []
    for rule in rules:
        for watch in rule["watchers"]:
            path = b64decode(rule["paths"][watch["file_id"]])
            if (only is None or path in only) and watcher_active(watch, original, positions):
                selected.append((rule, watch, path))
    if not selected:
        return []
    found = entries(list(dict.fromkeys(path for _, _, path in selected)))
    contents = contents or {}
    texts = {oid: data for oid, data in contents.items() if len(data) <= MAX_SCOPED_BLOB}
    stored = dict.fromkeys(
        stage.oid
        for rule, watch, path in selected
        if rule.get("endpoint_entries") is None
        and watch["op"] not in ("present", "missing")
        and (stage := found.get(path)) is not None
        and stage.mode in REGULAR
        and stage.oid not in contents
    )
    if stored:
        sizes = object_sizes(work, "blob", stored)
        texts.update(read_objects(work, "blob", (oid for oid in stored if sizes[oid] <= MAX_SCOPED_BLOB)))
    failures = []
    for rule, watch, path in selected:
        stage = found.get(path)
        exact = rule.get("endpoint_entries")
        if exact is not None:
            entry = exact[watch["file_id"]]
            satisfied = stage == (Stage(entry["mode"], entry["oid"]) if entry is not None else None)
        else:
            data = texts.get(stage.oid) if stage is not None and stage.mode in REGULAR else None
            satisfied = watcher_ok(watch, stage is not None, data)
        if not satisfied:
            failures.append((rule, watch, path))
    return failures


def _ruling_failure(rule: dict[str, Any], watch: dict[str, Any], path: bytes) -> str:
    expectation = (
        "changed from its confirmed exact endpoint"
        if rule.get("endpoint_entries") is not None
        else f"{watch['op']} {watch.get('text', '')!r}"
    )
    return f"ruling {rule['id']} ({rule['contract']!r}) failed: {display(path)} {expectation}"


def check_rulings(
    work: Path, state_dir: Path, original: str, candidate: str, *, failed_paths: set[bytes] | None = None
) -> list[str]:
    """Check every active replay watcher on the exact committed tree, even if no conflict occurred."""
    rules = [rule for rule in Ledger(state_dir).watcher_rules() if rule["original"] is not None]
    failures = watcher_failures(work, state_dir, rules, original, lambda paths: tree_entries(work, candidate, paths))
    if failed_paths is not None:
        failed_paths.update(
            path
            for rule, watch, path in failures
            if rule.get("endpoint_entries") is None and watch["file_id"] in rule["scope"]
        )
    return [_ruling_failure(*failure) for failure in failures]


def check_ruling_index(work: Path, state_dir: Path) -> list[str]:
    """Check committed and overlay decision predicates against the scoped stage-zero index."""
    # The confirmed endpoint is a committed tree object, not a constraint on
    # the user's independent staged/unstaged edits restored after verification.
    rules = [rule for rule in Ledger(state_dir).watcher_rules() if "endpoint_entries" not in rule]
    failures = watcher_failures(work, state_dir, rules, None, lambda paths: _index_entries(work, paths))
    return [_ruling_failure(*failure) for failure in failures]


def reorder_paths(state_dir: Path, original: str) -> set[bytes]:
    """Return only exact source-tip authorizations bound to this old reorder action."""
    return {
        b64decode(rule["paths"][entry["file_id"]])
        for rule in Ledger(state_dir).rules()
        for entry in rule["reorder_restore"]
        if entry["owner"] == original
    }
