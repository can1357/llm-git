from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from lgit.config import CommitConfig
from lgit.errors import ConfigError
from lgit.git import run_git_bytes
from lgit.rebase_config import parse_rebase_drivers
from lgit.rebase_producers import RecordCollision, RecordValue, is_produced, resolve_produced, verify_produced
from lgit.rebase_types import Conflict, Plan, Stage, Stop

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="offline producers run only under sandbox-exec or bubblewrap"
)


@pytest.fixture
def isolated() -> None:
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
        return
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return
    pytest.skip("offline producer sandbox is not installed")


def _git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    return run_git_bytes(args, cwd=repo, input_bytes=data).stdout


def _repo(tmp_path: Path, files: dict[str, bytes]) -> tuple[Path, Path, Plan]:
    repo, state = tmp_path / "work", tmp_path / "state"
    repo.mkdir()
    state.mkdir()
    _git(repo, "init", "--quiet", "--template=")
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _git(repo, "add", "--all")
    _git(
        repo,
        "-c",
        "user.name=Rebase Fixture",
        "-c",
        "user.email=rebase@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "base",
    )
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    return repo, state, Plan(head, head, head, (), (), (), True, False, "replay")


def _conflict(repo: Path, path: bytes, base: bytes | None, current: bytes | None, incoming: bytes | None) -> Conflict:
    stages = tuple(
        Stage("100644", _git(repo, "hash-object", "-w", "--stdin", data=entry).decode().strip())
        if entry is not None
        else None
        for entry in (base, current, incoming)
    )
    oid_len = len(next(stage.oid for stage in stages if stage is not None))
    lines = [b"0 " + b"0" * oid_len + b"\t" + path + b"\0"]
    lines.extend(
        f"{stage.mode} {stage.oid} {number}\t".encode() + path + b"\0"
        for number, stage in enumerate(stages, 1)
        if stage is not None
    )
    _git(repo, "update-index", "-z", "--index-info", data=b"".join(lines))
    return Conflict(path, *stages)


def _config(tmp_path: Path, **tables: object) -> CommitConfig:
    return CommitConfig(rebase_drivers=parse_rebase_drivers(tables).for_repo(tmp_path))


def test_driver_authority_is_scoped_to_trusted_root_and_phase(tmp_path: Path) -> None:
    entry = {
        "repo": str(tmp_path),
        "argv": ["/bin/sh"],
        "sources": ["src/**"],
        "outputs": ["model.json"],
        "phases": ["replay"],
    }
    table = {"generators": [entry]}
    registry = parse_rebase_drivers(table)
    assert not is_produced(CommitConfig(rebase_drivers=registry), b"model.json")
    assert not is_produced(CommitConfig(rebase_drivers=registry.for_repo(tmp_path / "elsewhere")), b"model.json")
    config = _config(tmp_path, **table)
    assert is_produced(config, b"model.json", "replay")
    assert not is_produced(config, b"model.json", "unstaged")
    with pytest.raises(ConfigError, match="overlapping registrations"):
        parse_rebase_drivers({"generators": [entry, entry]})
    with pytest.raises(ConfigError, match="invalid repository-relative path"):
        parse_rebase_drivers({"generators": [{**entry, "outputs": ["../escaped"]}]})


def test_sources_first_multi_output_chain_never_replays_stale_cache(tmp_path: Path, isolated: None) -> None:
    repo, state, plan = _repo(
        tmp_path,
        {
            "sources/name": b"first\n",
            "sources/version": b"1\n",
            "compile.sh": b'read -r name <sources/name\nread -r version <sources/version\nprintf \'"%s-%s"\' "$name" "$version" > compiled.json\nprintf \'"name:%s"\' "$name" > sibling.json\n',
            "package.sh": b'read -r value <sibling.json || :\nprintf \'{"value":%s}\' "$value" > final.json\n',
            "compiled.json": b'"base"',
            "sibling.json": b'"old sibling"',
            "final.json": b'{"value":"old sibling"}',
        },
    )
    inputs = _conflict(repo, b"sources/version", b"0\n", b"1\n", b"2\n")
    output = _conflict(repo, b"compiled.json", b'"base"', b'"current"', b'"incoming"')
    config = _config(
        tmp_path,
        generators=[
            {
                "repo": str(tmp_path),
                "argv": ["/bin/sh", "package.sh"],
                "sources": ["package.sh", "sibling.json"],
                "outputs": ["final.json"],
                "validator": "json",
                "allow_repo_code": True,
            },
            {
                "repo": str(tmp_path),
                "argv": ["/bin/sh", "compile.sh"],
                "sources": ["compile.sh", "sources/**"],
                "outputs": ["compiled.json", "sibling.json"],
                "validator": "json",
                "allow_repo_code": True,
            },
        ],
    )
    stop = Stop(repo, state, plan, "replay", plan.source, (output, inputs))
    result, reason = resolve_produced(stop, (output,), config)
    assert not result and reason is not None and "sources/version" in reason

    def resolve(version: str) -> list[bytes | None]:
        (repo / "sources/version").write_text(version + "\n")
        _git(repo, "add", "--", "sources/version")
        (repo / "sources/version").write_text("unstaged\n")
        result, reason = resolve_produced(Stop(repo, state, plan, "replay", plan.source, (output,)), (output,), config)
        assert reason is None
        assert [item.path for item in result] == [b"compiled.json", b"sibling.json", b"final.json"]
        assert result[1].expected is not None and result[2].expected is not None
        assert (repo / "compiled.json").read_bytes() == b'"base"'
        assert (repo / "sibling.json").read_bytes() == b'"old sibling"'
        return [item.data for item in result]

    assert resolve("2") == [b'"first-2"', b'"name:first"', b'{"value":"name:first"}']
    assert resolve("3") == [b'"first-3"', b'"name:first"', b'{"value":"name:first"}']


@pytest.mark.parametrize("unsafe", ["outside", "undeclared"])
def test_driver_writes_never_escape_snapshot(tmp_path: Path, isolated: None, unsafe: str) -> None:
    target = tmp_path / "outside"
    target.write_bytes(b"untouched")
    path = str(target) if unsafe == "outside" else "input.txt"
    repo, state, plan = _repo(
        tmp_path,
        {
            "input.txt": b"keep",
            "result.txt": b"old",
            "compile.sh": f"set -e\nprintf unsafe > '{path}'\nprintf result > result.txt\n".encode(),
        },
    )
    output = _conflict(repo, b"result.txt", b"old", b"current", b"incoming")
    stop = Stop(repo, state, plan, "replay", plan.source, (output,))
    entry = {
        "repo": str(tmp_path),
        "argv": ["/bin/sh", "compile.sh"],
        "sources": ["compile.sh", "input.txt"],
        "outputs": ["result.txt"],
    }
    edits, reason = resolve_produced(stop, (output,), _config(tmp_path, generators=[entry]))
    assert not edits and reason is not None and "not authorized" in reason
    edits, reason = resolve_produced(
        stop, (output,), _config(tmp_path, generators=[{**entry, "allow_repo_code": True}])
    )
    assert not edits and reason is not None
    assert "undeclared path 'input.txt'" in reason if unsafe == "undeclared" else "command exited" in reason
    assert target.read_bytes() == b"untouched"
    assert (repo / "input.txt").read_bytes() == b"keep"
    assert not list(state.glob("gen-*"))


def test_tool_inside_live_repository_is_not_separately_approved(tmp_path: Path, isolated: None) -> None:
    repo, state, plan = _repo(tmp_path, {"input.txt": b"keep", "result.txt": b"old"})
    tool = tmp_path / "live-tool"
    tool.write_bytes(b"#!/bin/sh\n")
    tool.chmod(0o755)
    output = _conflict(repo, b"result.txt", b"old", b"current", b"incoming")
    stop = Stop(repo, state, plan, "replay", plan.source, (output,))
    entry = {
        "repo": str(tmp_path),
        "argv": ["/bin/sh", "-c", "printf result > result.txt"],
        "sources": ["input.txt"],
        "outputs": ["result.txt"],
        "allow_repo_code": True,
        "tools": [str(tool)],
    }

    edits, reason = resolve_produced(stop, (output,), _config(tmp_path, generators=[entry]))

    assert not edits and reason is not None and "not a separately approved executable" in reason


def test_viewer_manifest_proves_the_discarded_bundle(tmp_path: Path, isolated: None) -> None:
    bundle = b"console.log(42)"
    digest = hashlib.sha256(bundle).digest()
    name = f"export-viewer-{digest.hex()}.js"
    integrity = "sha256-" + base64.b64encode(digest).decode("ascii")
    manifest = json.dumps({"file": name, "integrity": integrity, "size": len(bundle)})
    script = f"printf '%s' '{bundle.decode()}' > 'export-assets/{name}'\nprintf '%s' '{manifest}' > export-assets/viewer.json\n"
    repo, state, plan = _repo(tmp_path, {"build.sh": script.encode(), "export-assets/viewer.json": b"{}"})
    output = _conflict(repo, b"export-assets/viewer.json", b"{}", b'{"x":1}', b'{"x":2}')
    stop = Stop(repo, state, plan, "replay", plan.source, (output,))
    config = _config(
        tmp_path,
        generators=[
            {
                "repo": str(tmp_path),
                "argv": ["/bin/sh", "build.sh"],
                "sources": ["build.sh"],
                "outputs": ["export-assets/viewer.json"],
                "scratch": ["export-assets/*.js"],
                "validator": "export_viewer",
                "allow_repo_code": True,
            }
        ],
    )
    result, reason = resolve_produced(stop, (output,), config)
    assert reason is None and [item.data for item in result] == [manifest.encode()]
    assert not (repo / "export-assets" / name).exists()

    (repo / "build.sh").write_text(script.replace(bundle.decode(), "console.log(43)"))
    _git(repo, "add", "--", "build.sh")
    result, reason = resolve_produced(stop, (output,), config)
    assert not result and reason is not None and "hash, integrity, or size" in reason


# A tiny compact catalog with interned row indexes exposes the same module API as OMP.
_CATALOG_MODULE = b"""
export function openModelCatalog(value) { return value; }
export function getCatalogProviders(value) { return value.providers.map(([name]) => name); }
export function getCatalogProvider(value, provider) {
    const [, models] = value.providers.find(([name]) => name === provider);
    return Object.fromEntries(models.map(([id, index]) => [id, value.nodes[index]]));
}
export function encodeModelCatalog(catalog) {
    const nodes = [], providers = [];
    for (const provider in catalog) {
        const models = [];
        for (const id in catalog[provider]) {
            const row = catalog[provider][id];
            models.push([id, nodes.length]);
            nodes.push(Object.fromEntries(Object.keys(row).sort().map(key => [key, row[key]])));
        }
        providers.push([provider, models]);
    }
    return JSON.stringify({version: 1, keys: [], booleanShapes: [], nodes, compat: [], providers});
}
"""


def _compact(catalog: dict[str, dict[str, dict[str, object]]]) -> bytes:
    nodes: list[object] = []
    providers: list[object] = []
    for provider, records in sorted(catalog.items()):
        refs = []
        for model, row in sorted(records.items()):
            refs.append([model, len(nodes)])
            nodes.append(dict(sorted(row.items())))
        providers.append([provider, refs])
    return json.dumps(
        {"version": 1, "keys": [], "booleanShapes": [], "nodes": nodes, "compat": [], "providers": providers},
        separators=(",", ":"),
    ).encode()


def test_compact_provider_retirement_and_missing_vs_null_reencode(tmp_path: Path, isolated: None) -> None:
    if not (bun := shutil.which("bun")):
        pytest.skip("Bun is required for the approved OMP catalog bridge")
    base = _compact({"keep": {"model": {"flag": 1, "price": 1}}, "retired": {"old": {"flag": True}}})
    current = _compact(
        {"keep": {"model": {"flag": None, "price": 2}}, "retired": {"old": {"flag": True}, "new": {"flag": False}}}
    )
    incoming = _compact({"keep": {"model": {"price": 1, "capability": ["tools"]}}})
    repo, state, plan = _repo(tmp_path, {"src/model-catalog-format.ts": _CATALOG_MODULE, "models.json": base})
    output = _conflict(repo, b"models.json", base, current, incoming)
    stop = Stop(repo, state, plan, "replay", plan.source, (output,))
    config = _config(
        tmp_path,
        codecs=[
            {
                "repo": str(tmp_path),
                "path": "models.json",
                "bridge": "omp_catalog",
                "module": "src/model-catalog-format.ts",
                "argv": [bun],
                "allow_repo_code": True,
            }
        ],
    )
    pending: list[RecordCollision] = []
    assert resolve_produced(stop, (output,), config, collisions=pending) == ([], None)
    assert [item.pointer for item in pending] == [("keep", "model", "flag"), ("retired",)]
    flag, removed = pending
    assert flag.base == RecordValue(True, 1)
    assert flag.current == RecordValue(True, None)
    assert flag.incoming == RecordValue(False)
    assert removed.incoming == RecordValue(False)
    assert removed.current.value == {"old": {"flag": True}, "new": {"flag": False}}

    result, reason = resolve_produced(stop, (output,), config, choices={flag.key: "current", removed.key: "incoming"})
    expected = _compact({"keep": {"model": {"flag": None, "price": 2, "capability": ["tools"]}}})
    assert reason is None and len(result) == 1 and result[0].data == expected
    (repo / "models.json").write_bytes(expected)
    _git(repo, "add", "--", "models.json")
    clean = Stop(repo, state, plan, "replay", plan.source, ())
    assert verify_produced(clean, (b"models.json",), config) is None
    invalid = json.loads(expected)
    invalid["nodes"].append({"discarded": "unknown encoded residue"})
    (repo / "models.json").write_bytes(json.dumps(invalid, separators=(",", ":")).encode())
    _git(repo, "add", "--", "models.json")
    reason = verify_produced(clean, (b"models.json",), config)
    assert reason is not None and "round trip" in reason
