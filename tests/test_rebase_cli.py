from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from lgit import cli
from lgit.config import CommitConfig, RebaseCheck
from lgit.errors import ConfigError


def test_rebase_reserves_only_the_first_token() -> None:
    args = cli.parse_args(
        [
            "rebase",
            "refs/heads/old",
            "--onto",
            "refs/heads/main",
            "--reorder",
            "order.txt",
            "--no-merges",
            "--dry-run",
            "--context",
            "keep local callers",
            "--dir",
            "project",
            "--config",
            "user.toml",
            "--trace-output",
            "trace.jsonl",
            "--debug-output",
            "debug",
        ]
    )
    assert (args.where, args.onto, args.reorder) == ("refs/heads/old", "refs/heads/main", Path("order.txt"))
    assert (args.no_merges, args.dry_run, args.context) == (True, True, "keep local callers")
    assert (args.dir, args.config, args.trace_output, args.debug_output) == (
        "project",
        "user.toml",
        "trace.jsonl",
        "debug",
    )
    for legacy in (["--", "rebase", "somewhere"], ["--dry-run", "rebase", "somewhere"]):
        assert cli.parse_args(legacy).context == ["rebase", "somewhere"]


@pytest.mark.parametrize(
    ("argv", "resume", "abort", "context"),
    [
        (["--continue"], "", None, None),
        (["--continue=txn-17", "--context", "Keep both callers"], "txn-17", None, "Keep both callers"),
        (["--abort"], None, "", None),
        (["--abort", "txn-17"], None, "txn-17", None),
    ],
)
def test_rebase_recovery_optional_id(
    argv: list[str], resume: str | None, abort: str | None, context: str | None
) -> None:
    args = cli.parse_args(["rebase", *argv])
    assert (args.where, args.resume, args.abort, args.context) == (None, resume, abort, context)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "specify WHERE"),
        (["--onto", "main"], "specify WHERE"),
        (["origin/main", "--continue"], "--continue cannot be combined with WHERE"),
        (["--continue", "--abort"], "not allowed with argument --continue"),
        (["--continue", "--onto", "main"], "--continue cannot be combined with --onto"),
        (["--continue", "--reorder", "plan"], "--continue cannot be combined with --reorder"),
        (["--abort", "--no-merges"], "--abort cannot be combined with --no-merges"),
        (["--abort", "--dry-run"], "--abort cannot be combined with --dry-run"),
        (["--abort=txn-17", "--context", "oops"], "--abort cannot be combined with --context"),
        (["main", "--on", "other"], "unrecognized arguments: --on other"),
        (["main", "-m", "opus"], "unrecognized arguments: -m opus"),
    ],
)
def test_rebase_argument_errors(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["rebase", *argv])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.skipif(os.name != "posix", reason="rebase requires a POSIX checkout")
def test_rebase_dry_run_does_not_touch_the_checkout_or_load_credentials(
    repo: Path,
    run_git: Callable[..., subprocess.CompletedProcess[str]],
    tmp_path: Path,
) -> None:
    app = repo / "app.py"
    app.write_text("def value():\n    return 2\n", encoding="utf-8")
    run_git(repo, "add", "app.py")
    app.write_text("def value():\n    return 3\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("keep me\n", encoding="utf-8")
    head = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    status = run_git(repo, "status", "--porcelain=v1").stdout
    index = (repo / ".git" / "index").read_bytes()
    config_file, cache_dir = tmp_path / "user.toml", tmp_path / "cache"
    trace, debug = tmp_path / "trace.jsonl", tmp_path / "debug"
    missing_key = tmp_path / "does-not-exist"
    subdirectory = repo / "subdirectory"
    subdirectory.mkdir()
    config_file.write_text(
        f"api_key = {json.dumps(f'!cat {missing_key}')}\ncache_dir = {json.dumps(str(cache_dir))}\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    for name in ("LLM_GIT_API_KEY", "LLM_GIT_CACHE_DIR", "LLM_GIT_CACHE_DISABLED"):
        env.pop(name, None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lgit",
            "rebase",
            "HEAD",
            "--dry-run",
            "--dir",
            str(subdirectory),
            "--config",
            str(config_file),
            "--trace-output",
            str(trace),
            "--debug-output",
            str(debug),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert head in result.stdout + result.stderr
    assert (repo / ".git" / "index").read_bytes() == index
    assert run_git(repo, "status", "--porcelain=v1").stdout == status
    assert not cache_dir.exists()
    assert trace.read_text(encoding="utf-8")
    assert json.loads((debug / "timings.json").read_text(encoding="utf-8"))["phases"]


@pytest.mark.skipif(os.name != "posix", reason="the fixture uses POSIX executable paths")
def test_rebase_toml_preserves_repository_bound_argv_and_model_roles(tmp_path: Path) -> None:
    user_config = tmp_path / "config.toml"
    user_config.write_text(
        f"""summary_model = "small"
fast_model = "fast;backup"
analysis_model = "large"
rebase_oracle_model = "oracle;other"
rebase_parallelism = 3
rebase_publisher = ["/trusted/publish", "--profile", "local workspace"]

[[rebase_checks]]
repo = {json.dumps(str(tmp_path))}
name = "parser check"
paths = ["src/parser", "tests/test_parser.py"]
argv = ["/usr/bin/python3", "-m", "unittest", "tests.test_parser"]
cwd = "src"
timeout = 15
""",
        encoding="utf-8",
    )
    config = cli._load_config(cli.parse_args(["rebase", "HEAD", "--config", str(user_config)]))
    assert config.effective_rebase_worker_model == "fast;backup"
    assert config.effective_rebase_oracle_model == "oracle;other"
    assert config.effective_map_model == "small"
    assert config.rebase_parallelism == 3
    assert config.rebase_publisher == ["/trusted/publish", "--profile", "local workspace"]
    assert config.rebase_checks == [
        RebaseCheck(
            tmp_path,
            "parser check",
            ("src/parser", "tests/test_parser.py"),
            ("/usr/bin/python3", "-m", "unittest", "tests.test_parser"),
            "src",
            15,
        )
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rebase_parallelism", 0),
        ("rebase_parallelism", True),
        ("rebase_judge_min_files", -1),
        ("rebase_publisher", "one shell command"),
        ("rebase_publisher", ["", "publish"]),
        ("rebase_publisher", ["./local-script"]),
    ],
)
def test_rebase_rejects_invalid_parallelism_and_command_types(key: str, value: object) -> None:
    with pytest.raises(ConfigError, match=key):
        CommitConfig.from_mapping({key: value})


@pytest.mark.parametrize(("field", "value"), [("repo", "."), ("cwd", "../.."), ("paths", ["src/../.."]), ("argv", [])])
def test_check_registration_rejects_invalid_trust_scope(tmp_path: Path, field: str, value: object) -> None:
    check = {"repo": str(tmp_path), "name": "parser", "paths": ["src"], "argv": ["/trusted/check"], field: value}
    with pytest.raises(ConfigError, match=rf"rebase_checks.*\.{field}"):
        CommitConfig.from_mapping({"rebase_checks": [check]})


def _complete(shell: str, executable: str, tokens: list[str]) -> str:
    script = cli._completion_script(shell)
    words = shlex.join(tokens)
    match shell:
        case "bash":
            command = f'COMP_WORDS=({words}); COMP_CWORD={len(tokens) - 1}; _lgit; printf "%s\\n" "${{COMPREPLY[@]}}"'
            argv = [executable, "--noprofile", "--norc", "-c", script + command]
        case "fish":
            argv = [executable, "--no-config", "-c", script + f"complete -C '{words}'"]
        case "zsh":
            # Use zsh itself to evaluate the specs/route; print candidates instead of drawing a terminal menu.
            harness = """compdef() { :; }
_arguments() {
    if (( CURRENT == 2 )) && [[ $words[2] == reb ]]; then
        _lgit_context
    else
        print -rl -- "$@"
    fi
}
_wanted() { shift 3; "$@"; }
compadd() { print -rl -- "$@"; }
_files() { return 1; }
"""
            command = f"words=({words}); CURRENT={len(tokens)}; _lgit"
            argv = [executable, "-fc", harness + script + command]
        case "powershell":
            harness = """function Register-ArgumentCompleter {
    param([switch]$Native, [string]$CommandName, [scriptblock]$ScriptBlock)
    $script:completeLgit = $ScriptBlock
}
"""
            command = f"""
$line = '{words}'
$tokens = $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseInput($line, [ref]$tokens, [ref]$errors)
$command = $ast.EndBlock.Statements[0].PipelineElements[0]
& $script:completeLgit '{tokens[-1]}' $command $line.Length | ForEach-Object {{ $_.CompletionText }}
"""
            argv = [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", harness + script + command]
        case "elvish":
            argv = [executable, "-c", script + f"$edit:completion:arg-completer[lgit] {words}"]
        case _:
            raise AssertionError(shell)
    result = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=5)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish", "powershell", "elvish"])
def test_shell_completion_follows_first_token_route(shell: str) -> None:
    executable = shutil.which("pwsh" if shell == "powershell" else shell)
    if executable is None:
        pytest.skip(f"{shell} not installed")
    assert re.search(r"\brebase\b", _complete(shell, executable, ["lgit", "reb"]))
    rebase = _complete(shell, executable, ["lgit", "rebase", "--"])
    for option in ("--onto", "--reorder", "--no-merges", "--continue", "--abort", "--context"):
        assert option in rebase
    assert "--amend" not in rebase
    resolve = _complete(shell, executable, ["lgit", "resolve", "--"])
    assert "--dry-run" in resolve and "--context" in resolve and "--continue" not in resolve
    audit = _complete(shell, executable, ["lgit", "verify-rebase", "--"])
    assert "--old-base" in audit and "--json" in audit and "--amend" not in audit
    escaped = _complete(shell, executable, ["lgit", "--", "rebase", "--"])
    assert "--onto" not in escaped
