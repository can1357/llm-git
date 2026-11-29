"""Trusted, explicitly repository-bound rebase driver registrations."""

from __future__ import annotations

import glob
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import ConfigError

_PHASES = ("replay", "staged", "unstaged")


@dataclass(frozen=True, slots=True)
class DriverCommand:
    repo: Path
    argv: tuple[str, ...]
    cwd: str
    sources: tuple[str, ...]
    exclude: tuple[str, ...]
    phases: tuple[str, ...]
    allow_repo_code: bool
    tools: tuple[Path, ...]
    runtime: tuple[Path, ...]
    assets: tuple[tuple[str, Path], ...]
    timeout: int


@dataclass(frozen=True, slots=True)
class RebaseGenerator(DriverCommand):
    outputs: tuple[str, ...]
    scratch: tuple[str, ...]
    validator: str


@dataclass(frozen=True, slots=True)
class RebaseCodec(DriverCommand):
    path: str
    bridge: str
    module: str | None


@dataclass(frozen=True, slots=True)
class RebaseDrivers:
    generators: tuple[RebaseGenerator, ...] = ()
    codecs: tuple[RebaseCodec, ...] = ()
    bound_repo: Path | None = None

    def for_repo(self, root: Path) -> RebaseDrivers:
        """Select registrations using the live root, never a candidate checkout."""
        repo = root.resolve()
        return RebaseDrivers(
            tuple(gen for gen in self.generators if gen.repo == repo),
            tuple(codec for codec in self.codecs if codec.repo == repo),
            repo,
        )


def matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(PurePosixPath(path).full_match(pattern, case_sensitive=True) for pattern in patterns)


def _path(value: Any, *, cwd: bool = False, pattern: bool = False) -> str:
    if cwd and value == ".":
        return "."
    if not isinstance(value, str) or "\0" in value or "\\" in value:
        raise ValueError("expected a repository-relative POSIX path")
    parts = value.split("/")
    if any(part in ("", ".", "..") or part.casefold() == ".git" for part in parts):
        raise ValueError(f"invalid repository-relative path: {value!r}")
    if not pattern and glob.has_magic(value):
        raise ValueError(f"expected a literal path: {value!r}")
    return value


def _absolute(value: Any) -> Path:
    if not isinstance(value, str) or not os.path.isabs(value) or "\0" in value:
        raise ValueError("expected an absolute filesystem path")
    return Path(value).resolve()


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(s, str) or not s or "\0" in s for s in value):
        raise ValueError("expected a list of nonempty strings")
    return tuple(value)


def _fields(table: Any, allowed: set[str]) -> Mapping[str, Any]:
    if not isinstance(table, Mapping):
        raise ValueError("expected a table")
    unknown = table.keys() - allowed
    if unknown:
        raise ValueError(f"unrecognized field(s): {', '.join(sorted(unknown))}")
    return table


_COMMON = {
    "repo",
    "argv",
    "cwd",
    "sources",
    "exclude",
    "phases",
    "allow_repo_code",
    "tools",
    "runtime",
    "assets",
    "timeout",
}


def _command(table: Mapping[str, Any]) -> dict[str, Any]:
    argv = _strings(table["argv"])
    if not argv or not os.path.isabs(argv[0]):
        raise ValueError("argv must start with an absolute executable path")
    phases = _strings(table.get("phases", list(_PHASES)))
    if not phases or set(phases).difference((*_PHASES, "resolve")):
        raise ValueError("phases must select from replay, staged, unstaged, resolve")
    allow = table.get("allow_repo_code", False)
    timeout = table.get("timeout", 30)
    if type(allow) is not bool or type(timeout) is not int or not 1 <= timeout <= 300:
        raise ValueError("allow_repo_code must be boolean; timeout must be 1–300 seconds")
    assets = table.get("assets", {})
    if not isinstance(assets, Mapping):
        raise ValueError("assets must map repository-relative destinations to absolute offline inputs")
    return {
        "repo": _absolute(table["repo"]),
        "argv": argv,
        "cwd": _path(table.get("cwd", "."), cwd=True),
        "sources": tuple(_path(path, pattern=True) for path in _strings(table.get("sources", []))),
        "exclude": tuple(_path(path, pattern=True) for path in _strings(table.get("exclude", []))),
        "phases": phases,
        "allow_repo_code": allow,
        "tools": tuple(_absolute(path) for path in _strings(table.get("tools", []))),
        "runtime": tuple(_absolute(path) for path in _strings(table.get("runtime", []))),
        "assets": tuple(sorted((_path(dest), _absolute(src)) for dest, src in assets.items())),
        "timeout": timeout,
    }


def _generator(value: Any) -> RebaseGenerator:
    table = _fields(value, _COMMON | {"outputs", "scratch", "validator"})
    command = _command(table)
    outputs = tuple(_path(path) for path in _strings(table["outputs"]))
    scratch = tuple(_path(path, pattern=True) for path in _strings(table.get("scratch", [])))
    validator = table.get("validator", "nonempty")
    if not command["sources"] or not outputs or len(set(outputs)) != len(outputs):
        raise ValueError("generator requires sources and unique outputs")
    if validator not in ("nonempty", "json", "export_viewer") or (validator == "export_viewer" and len(outputs) != 1):
        raise ValueError("validator must be nonempty, json, or export_viewer (single manifest output)")
    return RebaseGenerator(**command, outputs=outputs, scratch=scratch, validator=validator)


def _codec(value: Any) -> RebaseCodec:
    table = _fields(value, _COMMON | {"path", "bridge", "module"})
    command = _command(table)
    path = _path(table["path"])
    bridge = table.get("bridge", "json")
    if bridge == "omp_catalog":
        module = _path(table["module"])
    elif bridge == "json" and "module" not in table:
        module = None
    else:
        raise ValueError("bridge must be json or omp_catalog (requires module)")
    return RebaseCodec(**command, path=path, bridge=bridge, module=module)


def parse_rebase_drivers(value: Any) -> RebaseDrivers:
    try:
        table = _fields(value, {"generators", "codecs"})
        generators, codecs = table.get("generators", []), table.get("codecs", [])
        if not isinstance(generators, list) or not isinstance(codecs, list):
            raise ValueError("generators and codecs must be arrays of tables")
        parsed = RebaseDrivers(tuple(map(_generator, generators)), tuple(map(_codec, codecs)))
        claimed: set[tuple[Path, str, str]] = set()
        commands: tuple[RebaseGenerator | RebaseCodec, ...] = (*parsed.generators, *parsed.codecs)
        for command in commands:
            outputs = command.outputs if isinstance(command, RebaseGenerator) else (command.path,)
            for path in outputs:
                for phase in command.phases:
                    key = (command.repo, phase, path)
                    if key in claimed:
                        raise ValueError(f"overlapping registrations for {path!r} during {phase}")
                    claimed.add(key)
        return parsed
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        raise ConfigError(f"Invalid [rebase_drivers]: {exc}") from exc
