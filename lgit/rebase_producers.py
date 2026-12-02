"""Source-first, offline rebase drivers registered by the user, not the repository."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .errors import LgitError
from .git import run_git_bytes
from .rebase_config import DriverCommand, RebaseCodec, RebaseGenerator, matches
from .rebase_types import Conflict, Resolution, Stage, Stop, write_json

if TYPE_CHECKING:
    from .config import CommitConfig

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
_REGULAR = {"100644", "100755"}
_MISSING = object()
_MAX_OUTPUT = 32 * 1024 * 1024
_DRIVER_VERSION = 1


class _DriverError(LgitError):
    pass


@dataclass(frozen=True, slots=True)
class RecordValue:
    present: bool
    value: JSON = None


@dataclass(frozen=True, slots=True)
class RecordCollision:
    key: str
    path: bytes
    pointer: tuple[str, ...]
    base: RecordValue
    current: RecordValue
    incoming: RecordValue


@dataclass(frozen=True, slots=True)
class _Input:
    stage: Stage
    data: bytes | None = None


@dataclass(slots=True)
class _Index:
    files: dict[str, _Input]
    unmerged: set[str]

    @classmethod
    def pinned(cls, entries: Mapping[bytes, Mapping[int, Stage]]) -> _Index:
        files: dict[str, _Input] = {}
        unmerged: set[str] = set()
        for path, slots in entries.items():
            name = os.fsdecode(path)
            if len(slots) == 1 and (stage := slots.get(0)) is not None:
                files[name] = _Input(stage)
            else:
                unmerged.add(name)
        return cls(files, unmerged)

    @classmethod
    def read(cls, stop: Stop) -> _Index:
        data = run_git_bytes(["ls-files", "--stage", "-z"], cwd=stop.work).stdout
        files: dict[str, _Input] = {}
        unmerged: set[str] = set()
        for item in data.split(b"\0"):
            if not item:
                continue
            meta, path = item.split(b"\t", 1)
            mode, oid, stage = meta.decode("ascii").split()
            name = os.fsdecode(path)
            if stage == "0":
                files[name] = _Input(Stage(mode, oid))
            else:
                unmerged.add(name)
        return cls(files, unmerged)

    def apply(self, result: Resolution, oid_len: int) -> None:
        path = os.fsdecode(result.path)
        self.unmerged.discard(path)
        if result.mode is None:
            self.files.pop(path, None)
            return
        assert result.data is not None
        oid = hashlib.new("sha1" if oid_len == 40 else "sha256", f"blob {len(result.data)}\0".encode("ascii"))
        oid.update(result.data)
        self.files[path] = _Input(Stage(result.mode, oid.hexdigest()), result.data)


def _outputs(command: DriverCommand) -> tuple[str, ...]:
    if isinstance(command, RebaseGenerator):
        return command.outputs
    assert isinstance(command, RebaseCodec)
    return (command.path,)


def _source(command: DriverCommand, path: str) -> bool:
    return path not in _outputs(command) and (
        (isinstance(command, RebaseCodec) and path == command.module)
        or (
            matches(path, command.sources)
            and not matches(path, command.exclude)
            and not (isinstance(command, RebaseGenerator) and matches(path, command.scratch))
        )
    )


def _commands(config: CommitConfig, phase: str | None) -> tuple[DriverCommand, ...]:
    registry = config.rebase_drivers
    if registry.bound_repo is None:
        return ()
    return tuple(
        command for command in (*registry.generators, *registry.codecs) if phase is None or phase in command.phases
    )


def is_produced(config: CommitConfig, path: bytes, phase: str | None = None) -> bool:
    name = os.fsdecode(path)
    return any(name in _outputs(command) for command in _commands(config, phase))


def is_regenerated(config: CommitConfig, path: bytes) -> bool:
    """Whether checkpoint verification regenerates the exact bytes of `path` from committed inputs.

    A codec output only has to round-trip, so it is not proof of the replayed content.
    """
    name = os.fsdecode(path)
    return any(
        isinstance(command, RebaseGenerator) and name in command.outputs for command in _commands(config, "replay")
    )


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def _parse_json(raw: bytes) -> JSON:
    def pairs(items: list[tuple[str, JSON]]) -> dict[str, JSON]:
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    def constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value {value}")

    def floating(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"non-finite JSON value {value}")
        return result

    return cast(JSON, json.loads(raw, object_pairs_hook=pairs, parse_constant=constant, parse_float=floating))


def _hash_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# Include directory and symlink identities without following symlinks or special files.
def _manifest(root: Path) -> dict[str, tuple[str, int, str]]:
    def visit(path: Path, name: str) -> None:
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            entries[name] = ("dir", stat.S_IMODE(mode), "")
            with os.scandir(path) as children:
                for child in children:
                    visit(path / child.name, name + "/" + child.name if name else child.name)
        elif stat.S_ISREG(mode):
            entries[name] = ("file", stat.S_IMODE(mode), _hash_file(path))
        elif stat.S_ISLNK(mode):
            entries[name] = ("link", 0, os.readlink(path))
        else:
            raise _DriverError(f"unsupported file kind in producer sandbox: {name}")

    entries: dict[str, tuple[str, int, str]] = {}
    visit(root, "")
    return entries


@dataclass(slots=True)
class _Context:
    command: DriverCommand
    sources: dict[str, _Input]
    executable: Path
    tools: tuple[Path, ...]
    backend: Path
    manifests: dict[Path, dict[str, tuple[str, int, str]]]
    key: str
    bridge: bytes | None


def _context(stop: Stop, index: _Index, command: DriverCommand) -> _Context:
    if not command.allow_repo_code:
        raise _DriverError("execution is not authorized (set allow_repo_code=true only in trusted configuration)")
    if sys.platform == "darwin":
        backend = Path("/usr/bin/sandbox-exec")
        if not backend.is_file():
            raise _DriverError("sandbox-exec is unavailable; offline driver cannot run")
    elif sys.platform.startswith("linux") and (program := shutil.which("bwrap")):
        backend = Path(program).resolve()
    else:
        raise _DriverError("install an offline sandbox backend (sandbox-exec or bubblewrap)")
    executable = Path(command.argv[0]).resolve(strict=True)
    # macOS /bin/sh is a launcher which execs the system's selected shell variant.
    sh_variant = (Path("/bin/bash"),) if sys.platform == "darwin" else ()
    tools = tuple(dict.fromkeys((executable, *command.tools, Path("/bin/sh").resolve(), *sh_variant)))
    for path in tools:
        if (
            not path.is_file()
            or not os.access(path, os.X_OK)
            or path.is_relative_to(stop.work.resolve())
            or path.is_relative_to(command.repo)
        ):
            raise _DriverError(f"tool is not a separately approved executable: {path}")
    sources = {name: entry for name, entry in index.files.items() if _source(command, name)}
    if isinstance(command, RebaseCodec) and command.module is not None and command.module not in sources:
        raise _DriverError(f"codec module is absent from the merged index: {command.module}")
    for name, entry in sources.items():
        if entry.stage.mode not in _REGULAR:
            raise _DriverError(f"driver input is not a regular file: {name}")
    read_paths = dict.fromkeys((*command.runtime, *(src for _, src in command.assets)))
    # Runtime paths are real, read-only host toolchain locations, not candidate inputs.
    work = stop.work.resolve()
    for path in read_paths:
        if path == Path(path.anchor) or path.is_relative_to(work) or work.is_relative_to(path):
            raise _DriverError(f"runtime/asset path overlaps the candidate: {path}")
    for path in command.runtime:
        if path.is_relative_to(command.repo) or command.repo.is_relative_to(path):
            raise _DriverError(f"read-only runtime path overlaps the live repository: {path}; use isolated assets")
    manifests = {path: _manifest(path) for path in read_paths}
    bridge = None
    if isinstance(command, RebaseCodec) and command.bridge == "omp_catalog":
        bridge = files("lgit").joinpath("rebase_catalog_bridge.ts").read_bytes()
    key = _digest(
        _json(
            (
                _DRIVER_VERSION,
                os.uname(),
                str(backend),
                _hash_file(backend),
                repr(command),
                stop.phase,
                [(str(path), _hash_file(path)) for path in tools],
                {str(path): manifest for path, manifest in manifests.items()},
                [(path, entry.stage.mode, entry.stage.oid) for path, entry in sorted(sources.items())],
                _digest(bridge) if bridge is not None else None,
            )
        )
    )
    return _Context(command, sources, executable, tools, backend, manifests, key, bridge)


def _mkdirs(root: Path, relative: Path) -> None:
    path = root
    for part in relative.parts:
        path /= part
        path.mkdir(exist_ok=True)
        if not stat.S_ISDIR(path.lstat().st_mode):
            raise _DriverError(f"snapshot directory is not a real directory: {relative}")


def _snapshot(stop: Stop, ctx: _Context, repo: Path) -> dict[str, tuple[str, int, str]]:
    repo.mkdir()
    stop.prefetch(entry.stage for entry in ctx.sources.values() if entry.data is None)
    for name, entry in ctx.sources.items():
        path = repo / name
        _mkdirs(repo, Path(name).parent)
        with path.open("xb") as file:
            file.write(entry.data if entry.data is not None else stop.blob(entry.stage))
        path.chmod(0o755 if entry.stage.mode == "100755" else 0o644)
    for dest, source in ctx.command.assets:
        target = repo / dest
        _mkdirs(repo, Path(dest).parent)
        if target.exists() or target.is_symlink():
            raise _DriverError(f"asset overlaps a tracked source: {dest}")
        if source.is_dir():
            shutil.copytree(source, target, symlinks=True)
        else:
            shutil.copy2(source, target)
        if _manifest(target) != ctx.manifests[source]:
            raise _DriverError(f"offline asset changed during snapshot: {source}")
    _mkdirs(repo, Path(ctx.command.cwd))
    for name in _outputs(ctx.command):
        _mkdirs(repo, Path(name).parent)
    snapshot = _manifest(repo)
    if any(name in snapshot for name in _outputs(ctx.command)):
        raise _DriverError("offline assets overlap a declared output")
    if any(name not in snapshot for name in ctx.sources):
        raise _DriverError("driver inputs alias on the sandbox filesystem")
    return snapshot


def _sandbox_argv(
    ctx: _Context,
    session: Path,
    cwd: Path,
    args: Sequence[str],
    logs: tuple[str, str],
) -> list[str]:
    system = tuple(
        Path(path)
        for path in (
            "/usr/lib",
            "/usr/lib64",
            "/lib",
            "/lib64",
            "/usr/share/zoneinfo",
            "/usr/share/icu",
            "/System/Library",
            "/Library/Apple/System/Library",
            "/etc/ld.so.cache",
        )
        if Path(path).exists()
    )
    tools = ctx.tools
    invocation = [str(ctx.executable), *args]
    folders = tuple(session / name for name in ("repo", "home", "tmp"))
    if sys.platform == "darwin":

        def rule(kind: str, path: Path) -> str:
            return f"({kind} {json.dumps(str(path), ensure_ascii=False)})"

        read = [
            rule("subpath", session),
            '(literal "/dev/null")',
            '(literal "/dev/urandom")',
            '(literal "/dev/random")',
        ]
        read.extend(
            rule("subpath" if path.is_dir() else "literal", path) for path in (*system, *ctx.command.runtime, *tools)
        )
        execute = " ".join(rule("literal", path) for path in tools)
        writes = " ".join(rule("subpath", path) for path in folders)
        writes += " " + " ".join(rule("literal", Path(path)) for path in logs)
        profile = "\n".join(
            (
                "(version 1)",
                "(deny default)",
                '(import "system.sb")',
                "(deny network*)",
                "(deny file-write*)",
                "(deny process-exec)",
                "(allow process-fork)",
                "(allow sysctl-read)",
                "(allow file-read-metadata)",
                f"(allow file-read-data {' '.join(read)})",
                f"(allow process-exec {execute})",
                f'(allow file-write* {writes} (literal "/dev/null"))',
            )
        )
        return [str(ctx.backend), "-p", profile, *invocation]
    cmd = [str(ctx.backend), "--unshare-all", "--die-with-parent", "--new-session", "--proc", "/proc", "--dev", "/dev"]
    mounted: list[Path] = []
    for path in sorted(set((*system, *ctx.command.runtime, *tools))):
        if any(path.is_relative_to(parent) for parent in mounted):
            continue
        cmd.extend(("--ro-bind", str(path), str(path)))
        mounted.append(path)
    for alias in {Path("/bin/sh"), Path(ctx.command.argv[0])}:
        target = alias.resolve()
        if target != alias and not any(alias.is_relative_to(parent) for parent in mounted):
            cmd.extend(("--ro-bind", str(target), str(alias)))
    cmd.extend(("--ro-bind", str(session), str(session)))
    for path in folders:
        cmd.extend(("--bind", str(path), str(path)))
    return [*cmd, "--chdir", str(cwd), "--", *invocation]


def _execute(ctx: _Context, session: Path, repo: Path, args: Sequence[str], data: bytes = b"") -> bytes:
    cwd = (repo / ctx.command.cwd).resolve(strict=True)
    if not cwd.is_relative_to(repo) or not cwd.is_dir():
        raise _DriverError("driver cwd is not an in-sandbox directory")
    home, temp = session / "home", session / "tmp"
    home.mkdir(exist_ok=True)
    temp.mkdir(exist_ok=True)
    # The private repository snapshot is not on PATH; approved tool directories are.
    path = os.pathsep.join(
        dict.fromkeys(str(p.parent) for p in (Path(ctx.command.argv[0]), *ctx.tools, Path("/bin/sh")))
    )
    env = {
        "HOME": str(home),
        "TMPDIR": str(temp),
        "PATH": path,
        "PWD": str(cwd),
        "LANG": "C",
        "LC_ALL": "C",
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": "0",
        "CI": "1",
        "BUN_INSTALL_CACHE_DIR": str(temp / "bun-cache"),
        "BUN_CONFIG_NO_INSTALL": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with tempfile.NamedTemporaryFile(dir=session) as out, tempfile.NamedTemporaryFile(dir=session) as err:
        with subprocess.Popen(
            _sandbox_argv(ctx, session, cwd, args, (out.name, err.name)),
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            start_new_session=True,
            umask=0o022,
        ) as process:
            try:
                process.communicate(data, timeout=ctx.command.timeout)
            except subprocess.TimeoutExpired as exc:
                raise _DriverError(f"approved command timed out after {ctx.command.timeout}s") from exc
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.returncode:
                err.seek(0)
                detail = err.read(4000).decode("utf-8", errors="replace").strip()
                raise _DriverError(
                    f"approved command exited {process.returncode}: {detail or 'no diagnostic on stderr'}"
                )
        out.seek(0)
        output = out.read(_MAX_OUTPUT + 1)
    if len(output) > _MAX_OUTPUT:
        raise _DriverError("approved command exceeded the stdout size limit")
    return output


def _cache_path(stop: Stop, key: str) -> Path:
    folder = stop.state_dir / "producer-cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}.json"


def _cache_get(path: Path) -> Any:
    try:
        with path.open("rb") as file:
            record = json.load(file)
        payload = record["payload"]
        if record["key"] == path.stem and record["sha256"] == _digest(_json(payload)):
            return payload
    except OSError, KeyError, ValueError, TypeError:
        pass  # Cache records are optional; a partial or corrupt record is never used.
    return None


def _cache_put(path: Path, payload: object) -> None:
    write_json(path, {"key": path.stem, "sha256": _digest(_json(payload)), "payload": payload})


def _scratch(path: str, patterns: tuple[str, ...]) -> bool:
    return matches(path, patterns) or matches(path + "/_", patterns)


def _check_writes(
    before: Mapping[str, tuple[str, int, str]],
    after: Mapping[str, tuple[str, int, str]],
    outputs: Sequence[str] = (),
    scratch: tuple[str, ...] = (),
) -> None:
    changes = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    for name in changes:
        if name in outputs or _scratch(name, scratch):
            continue
        if (
            name not in before
            and after[name][0] == "dir"
            and any(child.startswith(name + "/") and _scratch(child, scratch) for child in changes)
        ):
            continue
        raise _DriverError(f"approved command changed undeclared path {name or '.'!r}")


def _validate_outputs(
    generator: RebaseGenerator,
    repo: Path,
    after: Mapping[str, tuple[str, int, str]],
) -> dict[str, bytes]:
    outputs: dict[str, bytes] = {}
    for name in generator.outputs:
        if after.get(name, (None,))[0] != "file":
            raise _DriverError(f"generator did not write a regular output at {name}")
        path = repo / name
        if not 0 < path.stat().st_size <= _MAX_OUTPUT:
            raise _DriverError(f"generator output is empty or too large: {name}")
        data = path.read_bytes()
        if _digest(data) != after[name][2]:
            raise _DriverError(f"generator output changed after validation: {name}")
        if generator.validator == "json":
            _parse_json(data)
        outputs[name] = data
    if generator.validator == "export_viewer":
        manifest = _parse_json(next(iter(outputs.values())))
        if not isinstance(manifest, dict) or set(manifest) != {"file", "size", "integrity"}:
            raise _DriverError("invalid export-viewer manifest schema")
        filename = manifest["file"]
        assets = [
            asset
            for asset, item in after.items()
            if Path(asset).name == filename and item[0] == "file" and _scratch(asset, generator.scratch)
        ]
        if len(assets) != 1:
            raise _DriverError("export-viewer manifest does not identify one declared sandbox asset")
        asset = assets[0]
        digest = bytes.fromhex(after[asset][2])
        if (
            filename != f"export-viewer-{digest.hex()}.js"
            or manifest["integrity"] != "sha256-" + base64.b64encode(digest).decode("ascii")
            or type(manifest["size"]) is not int
            or manifest["size"] != (repo / asset).stat().st_size
        ):
            raise _DriverError("export-viewer asset hash, integrity, or size does not match its manifest")
    return outputs


def _generate(stop: Stop, ctx: _Context, generator: RebaseGenerator) -> dict[str, bytes]:
    cache = _cache_path(stop, ctx.key)
    stored = _cache_get(cache)
    if isinstance(stored, dict) and set(stored) == set(generator.outputs):
        try:
            return {name: base64.b64decode(value, validate=True) for name, value in stored.items()}
        except TypeError, ValueError:
            pass
    with tempfile.TemporaryDirectory(prefix="gen-", dir=stop.state_dir) as folder:
        session = Path(folder).resolve()
        repo = session / "repo"
        before = _snapshot(stop, ctx, repo)
        _execute(ctx, session, repo, ctx.command.argv[1:])
        after = _manifest(repo)
        _check_writes(before, after, generator.outputs, generator.scratch)
        result = _validate_outputs(generator, repo, after)
    _cache_put(cache, {name: base64.b64encode(data).decode("ascii") for name, data in result.items()})
    return result


def _catalog(value: JSON) -> dict[str, JSON]:
    if not isinstance(value, dict):
        raise _DriverError("codec must decode a provider → model ID → row object")
    for provider, models in value.items():
        if not provider or not isinstance(models, dict):
            raise _DriverError(f"invalid decoded provider: {provider!r}")
        for model, row in models.items():
            if not model or not isinstance(row, dict):
                raise _DriverError(f"invalid decoded model identity: {provider!r}/{model!r}")
    return value


class _CodecRun:
    def __init__(self, ctx: _Context, session: Path, repo: Path) -> None:
        self.ctx, self.session, self.repo = ctx, session, repo
        self.args: tuple[str, ...] = ctx.command.argv[1:]
        if ctx.bridge is not None:
            assert isinstance(ctx.command, RebaseCodec) and ctx.command.module is not None
            bridge = session / "bridge.ts"
            bridge.write_bytes(ctx.bridge)
            self.args += (str(bridge), str(repo / ctx.command.module))

    def call(self, op: str, raw: bytes) -> bytes:
        return _execute(self.ctx, self.session, self.repo, (*self.args, op), raw)

    def decode(self, raw: bytes) -> dict[str, JSON]:
        _parse_json(raw)
        return _catalog(_parse_json(self.call("decode", raw)))

    def encode(self, catalog: dict[str, JSON]) -> bytes:
        return self.call("encode", _json(catalog))

    def decode_lossless(self, raw: bytes) -> dict[str, JSON]:
        decoded = self.decode(raw)
        if self.encode(decoded).rstrip(b"\r\n") != raw.rstrip(b"\r\n"):
            raise _DriverError("codec round trip did not reproduce the encoded input (except final newline)")
        return decoded


def _equal(left: object, right: object) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False  # In particular, JSON booleans are not integers.
    if isinstance(left, dict):
        assert isinstance(right, dict)
        return left.keys() == right.keys() and all(_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        assert isinstance(right, list)
        return len(left) == len(right) and all(
            _equal(lvalue, rvalue) for lvalue, rvalue in zip(left, right, strict=True)
        )
    return left == right


def _record(value: JSON | object) -> RecordValue:
    return RecordValue(False) if value is _MISSING else RecordValue(True, cast(JSON, value))


def _merge_catalog(
    path: bytes,
    identity: str,
    stages: tuple[object, object, object],
    choices: Mapping[str, str],
    pending: list[RecordCollision],
) -> object:
    def merge(keys: tuple[str, ...], base: object, current: object, incoming: object) -> object:
        if _equal(current, incoming):
            return current
        if _equal(base, current):
            return incoming
        if _equal(base, incoming):
            return current
        # Merge records by stable fields, never array offsets. A provider or row deletion
        # versus an edit (including a brand new row) conflicts at that parent boundary.
        if isinstance(current, dict) and isinstance(incoming, dict) and (base is _MISSING or isinstance(base, dict)):
            ancestor = base if isinstance(base, dict) else {}
            merged: dict[str, JSON] = {}
            for field in sorted(ancestor.keys() | current.keys() | incoming.keys()):
                value = merge(
                    (*keys, field),
                    ancestor.get(field, _MISSING),
                    current.get(field, _MISSING),
                    incoming.get(field, _MISSING),
                )
                if value is not _MISSING:
                    merged[field] = cast(JSON, value)
            return merged
        key = _digest(_json((identity, keys)))
        match choices.get(key):
            case "base":
                return base
            case "current":
                return current
            case "incoming":
                return incoming
            case None:
                pending.append(RecordCollision(key, path, keys, _record(base), _record(current), _record(incoming)))
                return _MISSING
            case _:
                raise _DriverError(f"invalid resolution for normalized key {keys!r}")

    return merge((), *stages)


def _artifact_mode(conflict: Conflict) -> str:
    base, current, incoming = (
        stage.mode if stage else None for stage in (conflict.base, conflict.current, conflict.incoming)
    )
    if any(mode is not None and mode not in _REGULAR for mode in (base, current, incoming)):
        raise _DriverError(f"unsupported output file kind: {os.fsdecode(conflict.path)}")
    if current is None or incoming is None:
        mode = current or incoming
    elif current == incoming or base == incoming:
        mode = current
    elif base == current:
        mode = incoming
    else:
        mode = None
    if mode is None:
        raise _DriverError(f"ambiguous output mode: {os.fsdecode(conflict.path)}")
    return mode


def _codec_resolution(
    stop: Stop,
    ctx: _Context,
    conflict: Conflict,
    choices: Mapping[str, str],
    pending: list[RecordCollision],
) -> Resolution | None:
    entries = (conflict.base, conflict.current, conflict.incoming)
    if any(stage is not None and stage.mode not in _REGULAR for stage in entries):
        raise _DriverError("codec path is not a regular file at all present stages")
    identity = _digest(
        _json(
            (
                ctx.key,
                os.fsdecode(conflict.path),
                stop.head,
                stop.original,
                [(stage.mode, stage.oid) if stage else None for stage in entries],
            )
        )
    )
    with tempfile.TemporaryDirectory(prefix="codec-", dir=stop.state_dir) as folder:
        session = Path(folder).resolve()
        repo = session / "repo"
        before = _snapshot(stop, ctx, repo)
        runner = _CodecRun(ctx, session, repo)
        stop.prefetch(entries)
        values: list[object] = []
        for stage in entries:
            if stage is None:
                values.append(_MISSING)
                continue
            path = _cache_path(stop, _digest(_json((ctx.key, stage.oid, "decoded"))))
            stored = _cache_get(path)
            if isinstance(stored, dict):
                decoded = _catalog(stored)
            else:
                decoded = runner.decode_lossless(stop.blob(stage))
                _check_writes(before, _manifest(repo))
                _cache_put(path, decoded)
            values.append(decoded)
        base, current, incoming = values
        start = len(pending)
        merged = _merge_catalog(conflict.path, identity, (base, current, incoming), choices, pending)
        if len(pending) != start:
            return None
        if merged is _MISSING:
            return Resolution(conflict.path, None, driver="codec")
        mode = _artifact_mode(conflict)
        normalized = _catalog(cast(JSON, merged))
        raw = runner.encode(normalized)
        if not _equal(runner.decode_lossless(raw), normalized):
            raise _DriverError("encoded resolution loses normalized model data")
        _check_writes(before, _manifest(repo))
        return Resolution(conflict.path, mode, data=raw, driver="codec")


def _gen_resolutions(
    stop: Stop,
    ctx: _Context,
    generator: RebaseGenerator,
    original: _Index,
    conflicts: Mapping[str, Conflict],
) -> list[Resolution]:
    result: list[Resolution] = []
    for name, data in _generate(stop, ctx, generator).items():
        if (conflict := conflicts.get(name)) is not None:
            result.append(Resolution(conflict.path, _artifact_mode(conflict), data=data, driver="generator"))
        elif (entry := original.files.get(name)) is None:
            raise _DriverError(f"generated sibling {name!r} is not tracked in the candidate; stage it explicitly")
        elif entry.stage.mode not in _REGULAR:
            raise _DriverError(f"generated sibling {name!r} is not a regular file")
        elif stop.blob(entry.stage) != data:
            result.append(
                Resolution(os.fsencode(name), entry.stage.mode, data=data, driver="generator", expected=entry.stage)
            )
    return result


def _producer_work(commands: Sequence[DriverCommand], names: set[str]) -> list[DriverCommand]:
    work = [command for command in commands if names.intersection(_outputs(command))]
    affected = {name for command in work for name in _outputs(command)}
    # Include clean consumers: writing a clean sibling can invalidate a downstream artifact.
    while True:
        downstream = [
            command
            for command in commands
            if command not in work
            and isinstance(command, RebaseGenerator)
            and any(_source(command, path) for path in affected)
        ]
        if not downstream:
            break
        work.extend(downstream)
        affected.update(name for command in downstream for name in _outputs(command))
    return work


@dataclass(frozen=True, slots=True)
class ProducerScope:
    outputs: frozenset[bytes]
    inputs: frozenset[bytes]

    @property
    def paths(self) -> frozenset[bytes]:
        return self.outputs | self.inputs


def producer_scope(config: CommitConfig, outputs: set[bytes], indexed: set[bytes], *, phase: str) -> ProducerScope:
    """Report the read and write authority required by selected producer registrations."""
    work = _producer_work(_commands(config, phase), {os.fsdecode(path) for path in outputs})
    if not work:
        return ProducerScope(frozenset(), frozenset())
    return ProducerScope(
        frozenset(os.fsencode(name) for command in work for name in _outputs(command)),
        frozenset(path for path in indexed if any(_source(command, os.fsdecode(path)) for command in work)),
    )


def resolve_produced(
    stop: Stop,
    conflicts: Sequence[Conflict],
    config: CommitConfig,
    *,
    choices: Mapping[str, str] | None = None,
    collisions: list[RecordCollision] | None = None,
    pinned_index: Mapping[bytes, Mapping[int, Stage]] | None = None,
) -> tuple[list[Resolution], str | None]:
    """Plan virtual source-first output edits; only the controller writes them to the index."""
    by_name = {os.fsdecode(conflict.path): conflict for conflict in conflicts}
    work = _producer_work(_commands(config, "resolve" if stop.live is not None else stop.phase), set(by_name))
    if not work:
        return [], None
    original = _Index.read(stop) if pinned_index is None else _Index.pinned(pinned_index)
    index = _Index(original.files.copy(), original.unmerged.copy())
    result: list[Resolution] = []
    pending: list[RecordCollision] = []
    failed: list[str] = []
    blockers: set[str] = set()
    while work:
        waiting = {path for command in work for path in _outputs(command)}
        ready = [
            command
            for command in work
            if not any(_source(command, path) for path in index.unmerged | waiting | blockers)
        ]
        if not ready:
            if not pending and not failed:
                paths = sorted(path for path in index.unmerged | waiting if any(_source(cmd, path) for cmd in work))
                failed.append(f"generated inputs are not resolved (or dependency cycle): {', '.join(paths)}")
            break
        for command in ready:
            work.remove(command)
            label = ", ".join(_outputs(command))
            try:
                ctx = _context(stop, index, command)
                if isinstance(command, RebaseGenerator):
                    edits = _gen_resolutions(stop, ctx, command, original, by_name)
                else:
                    assert isinstance(command, RebaseCodec)
                    edit = _codec_resolution(stop, ctx, by_name[command.path], choices or {}, pending)
                    edits = [edit] if edit is not None else []
                    if edit is None:
                        blockers.add(command.path)
                result.extend(edits)
                for resolution in edits:
                    index.apply(resolution, len(stop.head))
            except (LgitError, OSError, ValueError, RuntimeError) as exc:
                blockers.update(_outputs(command))
                failed.append(f"{label}: {exc}")
    if collisions is not None:
        collisions.extend(pending)
    elif pending:
        failed.append(
            "unresolved normalized model keys: "
            + ", ".join(f"{os.fsdecode(item.path)}:{'/'.join(item.pointer) or '/'}" for item in pending)
        )
    return result, "; ".join(failed) or None


def verify_produced(stop: Stop, changed: Sequence[bytes], config: CommitConfig) -> str | None:
    """Prove registered artifacts at a clean checkpoint without altering its index or files."""
    names = {os.fsdecode(path) for path in changed}
    work = [
        command
        for command in _commands(config, stop.phase)
        if names.intersection(_outputs(command)) or any(_source(command, path) for path in names)
    ]
    if not work:
        return None
    index = _Index.read(stop)
    for command in work:
        try:
            ctx = _context(stop, index, command)
            if isinstance(command, RebaseGenerator):
                for name, data in _generate(stop, ctx, command).items():
                    entry = index.files.get(name)
                    if entry is None or entry.stage.mode not in _REGULAR or stop.blob(entry.stage) != data:
                        raise _DriverError(
                            f"{name} does not match its committed inputs; regenerate it at this checkpoint"
                        )
            else:
                assert isinstance(command, RebaseCodec)
                entry = index.files.get(command.path)
                if entry is None:  # A clean, intentional catalog deletion has no encoded data.
                    continue
                if entry.stage.mode not in _REGULAR:
                    raise _DriverError(f"{command.path} is not a regular file")
                cache = _cache_path(stop, _digest(_json((ctx.key, entry.stage.oid, "decoded"))))
                if _cache_get(cache) is not None:
                    continue
                with tempfile.TemporaryDirectory(prefix="codec-", dir=stop.state_dir) as folder:
                    session = Path(folder).resolve()
                    repo = session / "repo"
                    before = _snapshot(stop, ctx, repo)
                    decoded = _CodecRun(ctx, session, repo).decode_lossless(stop.blob(entry.stage))
                    _check_writes(before, _manifest(repo))
                _cache_put(cache, decoded)
        except (LgitError, OSError, ValueError, RuntimeError) as exc:
            return f"{', '.join(_outputs(command))}: {exc}"
    return None
