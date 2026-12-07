"""Configuration loading for the llm-git Python runtime."""

from __future__ import annotations

import os
import subprocess
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from .errors import ConfigError
from .models import (
    ApiMode,
    CategoryConfig,
    CategoryMatch,
    ResolvedApiMode,
    TypeConfig,
    default_categories,
    default_classifier_hint,
    default_types,
)
from .rebase_config import RebaseDrivers, parse_rebase_drivers

DEFAULT_API_BASE_URL = "http://localhost:4000"
DEFAULT_ANALYSIS_MODEL = "claude-opus-4.8"
DEFAULT_SUMMARY_MODEL = "claude-haiku-4-5"
DEFAULT_CONFIG_SUBPATH = Path(".config/llm-git/config.toml")
DEFAULT_JUDGMENT_BASE_URL = "https://api.typesafe.ai"
DEFAULT_JUDGMENT_MODEL = "jev-latest"

DEFAULT_EXCLUDED_FILES = [
    "Cargo.lock",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "shrinkwrap.yaml",
    "bun.lock",
    "bun.lockb",
    "deno.lock",
    "composer.lock",
    "Gemfile.lock",
    "poetry.lock",
    "Pipfile.lock",
    "pdm.lock",
    "uv.lock",
    "go.sum",
    "flake.lock",
    "pubspec.lock",
    "Podfile.lock",
    "Packages.resolved",
    "mix.lock",
    "packages.lock.json",
    "gradle.lockfile",
]

DEFAULT_LOW_PRIORITY_EXTENSIONS = [
    ".lock",
    ".snap",
    ".sum",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".md",
    ".txt",
    ".log",
    ".tmp",
    ".bak",
]

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True, slots=True)
class RebaseCheck:
    """A targeted verification command authorized for one repository."""

    repo: Path
    name: str
    paths: tuple[str, ...]
    argv: tuple[str, ...]
    cwd: str = "."
    timeout: int = 60


@dataclass(slots=True)
class CommitConfig:
    """Runtime configuration loaded from defaults, TOML, and environment."""

    api_base_url: str = DEFAULT_API_BASE_URL
    api_mode: ApiMode = ApiMode.AUTO
    # Sent as `reasoning_effort` on every chat-completions request; None = provider default.
    reasoning_effort: str | None = "low"
    api_key: str | None = None
    request_timeout_secs: int = 120
    connect_timeout_secs: int = 30
    disable_git_background_features: bool = True
    summary_guideline: int = 72
    summary_soft_limit: int = 96
    summary_hard_limit: int = 128
    max_retries: int = 3
    initial_backoff_ms: int = 1000
    auto_fast_threshold_lines: int = 200
    max_diff_length: int = 100000
    max_diff_tokens: int = 25000
    wide_change_threshold: float = 0.50
    analysis_model: str = DEFAULT_ANALYSIS_MODEL
    summary_model: str = DEFAULT_SUMMARY_MODEL
    map_model: str = ""
    fast_model: str = ""
    legacy_model: str | None = None
    rebase_worker_model: str = ""
    rebase_oracle_model: str = ""
    rebase_parallelism: int = 6
    rebase_judge_min_files: int = 0
    rebase_drivers: RebaseDrivers = field(default_factory=RebaseDrivers)
    rebase_checks: list[RebaseCheck] = field(default_factory=list)
    rebase_publisher: list[str] = field(default_factory=list)
    excluded_files: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDED_FILES))
    low_priority_extensions: list[str] = field(default_factory=lambda: list(DEFAULT_LOW_PRIORITY_EXTENSIONS))
    max_detail_tokens: int = 200
    wide_change_abstract: bool = True
    exclude_old_message: bool = True
    gpg_sign: bool = False
    signoff: bool = False
    types: dict[str, TypeConfig] = field(default_factory=default_types)
    classifier_hint: str = field(default_factory=default_classifier_hint)
    categories: list[CategoryConfig] = field(default_factory=default_categories)
    changelog_enabled: bool = True
    changelog_revise: bool = True
    map_reduce_enabled: bool = True
    map_reduce_threshold: int = 5000
    map_batch_token_budget: int = 16000
    cache_enabled: bool = True
    cache_ttl_days: int = 14
    cache_dir: str | None = None
    # Optional directory of <family>.md prompt overrides; empty = packaged prompts only.
    prompts_dir: str = ""
    # Typed judgments (TypeSafe jev): hunk-level mechanical-change detection and compose
    # hunk binding. Disabled when no key is configured; `TYPESAFE_API_KEY` is the env fallback.
    judgment_enabled: bool = True
    judgment_api_key: str | None = None
    judgment_base_url: str = DEFAULT_JUDGMENT_BASE_URL
    judgment_model: str = DEFAULT_JUDGMENT_MODEL
    # Hunks judged mechanical with at least this probability are pruned from LLM-bound diffs.
    # Imports, re-exports, and signature pass-through score 0.75-0.9; behaviour changes score
    # under 0.3; self-contained fixture edits land around 0.5-0.7, so 0.7 keeps them: a kept
    # mechanical hunk only costs tokens, a pruned intent hunk costs the message.
    mechanical_hunk_threshold: float = 0.7
    # Diffs estimated below this many tokens skip pruning. The judgment round trip is a
    # flat ~1s and bills ~1/6 of a flash-tier model's input rate on the whole diff, so it
    # only pays once the diff is large enough that a 20-40% cut saves real model time.
    mechanical_prune_min_tokens: int = 5000
    # Pruning also requires the analysis model's input rate (USD per million, from the
    # bundled rate table; unknown models count as expensive) to be at least this. Judging
    # bills ~2x the diff at $0.042/M, so a $0.25/M flash model loses money on it while a
    # $1+/M model saves. Measured A/B on flash-lite: cost +10-25%, latency +1s, quality even.
    mechanical_prune_min_model_rate: float = 1.0
    # Also ask the judge each kept hunk's commit type and hint it on the hunk header
    # (`[judged: fix]`). Costs ~87 judgment tokens per hunk (~40% of the judgment bill).
    mechanical_kind_hints: bool = True
    # Changelog generation is skipped when the change is judged user-visible with a
    # probability below this (0 disables the gate). Releases/tests score ~0.1, refactors
    # ~0.75, features/fixes ~0.9+, so 0.3 only skips plainly internal changes.
    changelog_gate_threshold: float = 0.3
    # The gate is a serial ~0.8s round trip on the changelog path. For fast-mode commits
    # (<= auto_fast_threshold_lines, roughly <= 8k diff tokens) that path is the critical
    # path and the changelog call it might save costs ~$0.001, so no gate; on the standard
    # path analysis + summary hide it and the call it saves is several times dearer.
    changelog_gate_min_tokens: int = 8000
    # Generated changelog entries judged to restate an existing Unreleased entry with at
    # least this probability are dropped.
    changelog_duplicate_threshold: float = 0.6
    _secrets_resolved: bool = field(default=False, init=False, repr=False, compare=False)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None, *, resolve_secrets: bool = True) -> Self:
        """Load configuration from the default path or ``LLM_GIT_CONFIG``."""
        config_path = _selected_config_path(path)
        if config_path is not None and config_path.exists():
            return cls.from_file(config_path, resolve_secrets=resolve_secrets)
        config = cls()
        config._finalize(resolve_secrets=resolve_secrets)
        return config

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], *, resolve_secrets: bool = True) -> Self:
        """Load configuration from a TOML file, then apply environment overrides."""
        config_path = Path(path).expanduser()
        try:
            contents = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Failed to read config {config_path}: {exc}") from exc
        try:
            data = tomllib.loads(contents)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Failed to parse config {config_path}: {exc}") from exc
        config = cls.from_mapping(data)
        config._finalize(resolve_secrets=resolve_secrets)
        return config

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Self:
        """Build configuration from a TOML-compatible mapping."""
        kwargs: dict[str, Any] = {}
        for raw_key, value in data.items():
            key = _normalize_config_key(str(raw_key))
            if key == "model":
                kwargs["legacy_model"] = None if value is None else str(value)
            elif key == "api_mode":
                kwargs[key] = ApiMode.from_raw(str(value))
            elif key == "types":
                kwargs[key] = _parse_types(value)
            elif key == "categories":
                kwargs[key] = _parse_categories(value)
            elif key in _FIELD_COERCERS:
                kwargs[key] = _FIELD_COERCERS[key](value)
        return cls(**kwargs)

    @property
    def effective_map_model(self) -> str:
        """Return the model for map-phase calls: ``map_model``, falling back to ``summary_model``."""
        return self.map_model or self.summary_model

    @property
    def effective_fast_model(self) -> str:
        """Return the model for fast-mode single calls: ``fast_model``, falling back to ``summary_model``."""
        return self.fast_model or self.summary_model

    @property
    def effective_rebase_worker_model(self) -> str:
        return self.rebase_worker_model or self.effective_fast_model

    @property
    def effective_rebase_oracle_model(self) -> str:
        return self.rebase_oracle_model or self.analysis_model

    @property
    def resolved_api_mode(self) -> ResolvedApiMode:
        """Return the concrete API protocol selected for this configuration."""
        return ResolvedApiMode.from_api_mode(self.api_mode, self.api_base_url)

    def resolve_api_mode(self, model_name: str | None = None) -> ResolvedApiMode:
        """Return the concrete API protocol; ``model_name`` is accepted for compatibility."""
        return self.resolved_api_mode

    def _finalize(self, *, resolve_secrets: bool) -> None:
        _apply_env_overrides(self)
        self._normalize_models()
        if resolve_secrets:
            self.resolve_secrets()
        self._apply_prompts_dir()

    def resolve_secrets(self) -> None:
        """Resolve configured key helpers once, when credentials are needed."""
        if self._secrets_resolved:
            return
        if self.api_key is not None:
            self.api_key = _resolve_config_value(self.api_key)
        if self.judgment_api_key is not None:
            self.judgment_api_key = _resolve_config_value(self.judgment_api_key) or None
        self._secrets_resolved = True

    def _normalize_models(self) -> None:
        if self.legacy_model:
            model = self.legacy_model
            self.analysis_model = model
            if self.summary_model == DEFAULT_SUMMARY_MODEL:
                self.summary_model = model

    def _apply_prompts_dir(self) -> None:
        from .templates import set_prompts_dir

        set_prompts_dir(Path(self.prompts_dir).expanduser() if self.prompts_dir else None)


def default_config_path() -> Path:
    """Return the default llm-git TOML config path for the current user."""
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
    if not home:
        raise ConfigError("No home directory found (tried HOME and USERPROFILE)")
    return Path(home).joinpath(DEFAULT_CONFIG_SUBPATH)


def _selected_config_path(path: str | os.PathLike[str] | None) -> Path | None:
    if path is not None:
        return Path(path).expanduser()
    if custom_path := os.environ.get("LLM_GIT_CONFIG"):
        return Path(custom_path).expanduser()
    try:
        return default_config_path()
    except ConfigError:
        return None


def _apply_env_overrides(config: CommitConfig) -> None:
    if "LLM_GIT_API_URL" in os.environ:
        config.api_base_url = os.environ["LLM_GIT_API_URL"]
    if "LLM_GIT_API_KEY" in os.environ:
        config.api_key = os.environ["LLM_GIT_API_KEY"]
    if "LLM_GIT_API_MODE" in os.environ:
        config.api_mode = _parse_api_mode(os.environ["LLM_GIT_API_MODE"])
    if value := os.environ.get("LLM_GIT_DISABLE_GIT_BACKGROUND_FEATURES"):
        parsed = _parse_env_bool(value)
        if parsed is not None:
            config.disable_git_background_features = parsed
    if value := os.environ.get("LLM_GIT_CACHE_DISABLED"):
        parsed = _parse_env_bool(value)
        if parsed is not None:
            config.cache_enabled = not parsed
    if value := os.environ.get("LLM_GIT_CACHE_TTL_DAYS"):
        try:
            config.cache_ttl_days = int(value.strip())
        except ValueError:
            pass
    if "LLM_GIT_CACHE_DIR" in os.environ:
        value = os.environ["LLM_GIT_CACHE_DIR"].strip()
        config.cache_dir = value or None
    if value := os.environ.get("LLM_GIT_JUDGMENT_DISABLED"):
        parsed = _parse_env_bool(value)
        if parsed is not None:
            config.judgment_enabled = not parsed
    # TypeSafe's own variables are fallbacks only: an explicit config value wins.
    if config.judgment_api_key is None and (value := os.environ.get("TYPESAFE_API_KEY", "").strip()):
        config.judgment_api_key = value
    if config.judgment_base_url == DEFAULT_JUDGMENT_BASE_URL and (
        value := os.environ.get("TYPESAFE_BASE_URL", "").strip()
    ):
        config.judgment_base_url = value


def _parse_env_bool(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    return None


def _parse_api_mode(value: str) -> ApiMode:
    match value.strip().lower().replace("_", "-"):
        case "chat" | "chat-completions":
            return ApiMode.CHAT_COMPLETIONS
        case "anthropic" | "messages" | "anthropic-messages":
            return ApiMode.ANTHROPIC_MESSAGES
        case _:
            return ApiMode.AUTO


def _resolve_config_value(raw: str) -> str:
    value = raw.strip()
    if not value.startswith("!"):
        return raw
    command = value[1:].strip()
    if not command:
        raise ConfigError("api_key command is empty")
    if command == "cat" or command.startswith("cat "):
        path_text = command[3:].strip()
        if not path_text:
            raise ConfigError("api_key `!cat` command requires a path")
        path = Path(path_text).expanduser()
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"api_key `!cat` failed to read {path}: {exc}") from exc
    try:
        output = subprocess.run(
            ["/bin/sh", "-c", command],
            check=False,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
        )
    except OSError as exc:
        raise ConfigError(f"api_key `!{command}` failed to spawn: {exc}") from exc
    if output.returncode != 0:
        stderr = output.stderr.strip()
        raise ConfigError(f"api_key `!{command}` exited with status {output.returncode}: {stderr}")
    return output.stdout.strip()


def _normalize_config_key(key: str) -> str:
    return key.strip().replace("-", "_")


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        parsed = _parse_env_bool(value)
        if parsed is not None:
            return parsed
    return bool(value)


def _to_int(value: Any) -> int:
    return int(value)


def _to_float(value: Any) -> float:
    return float(value)


def _to_str(value: Any) -> str:
    return str(value)


def _to_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _to_str_tuple(value: Any) -> tuple[str, ...]:
    return tuple(_to_str_list(value))


def _parse_types(value: Any) -> dict[str, TypeConfig]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(name).strip().lower(): _parse_type_config(config) for name, config in value.items()}
    types: dict[str, TypeConfig] = {}
    for item in value:
        if not isinstance(item, Mapping) or "name" not in item:
            raise ConfigError("types entries must be tables with a name")
        name = str(item["name"]).strip().lower()
        types[name] = _parse_type_config(item)
    return types


def _parse_type_config(value: Any) -> TypeConfig:
    if isinstance(value, str):
        return TypeConfig(description=value)
    if not isinstance(value, Mapping):
        raise ConfigError("type config entries must be tables or strings")
    return TypeConfig(
        description=str(value.get("description", "")),
        diff_indicators=_to_str_tuple(value.get("diff_indicators", ())),
        file_patterns=_to_str_tuple(value.get("file_patterns", ())),
        examples=_to_str_tuple(value.get("examples", ())),
        hint=str(value.get("hint", "")),
        aliases=_to_str_tuple(value.get("aliases", ())),
    )


def _parse_categories(value: Any) -> list[CategoryConfig]:
    if value is None:
        return []
    return [_parse_category_config(item) for item in value]


def _parse_category_config(value: Any) -> CategoryConfig:
    if isinstance(value, str):
        return CategoryConfig(name=value)
    if not isinstance(value, Mapping):
        raise ConfigError("category entries must be tables or strings")
    match_data = value.get("match", {})
    if not isinstance(match_data, Mapping):
        raise ConfigError("category match entries must be tables")
    return CategoryConfig(
        name=str(value.get("name", "")),
        header=_to_optional_str(value.get("header")),
        match=CategoryMatch(
            types=_to_str_tuple(match_data.get("types", ())),
            body_contains=_to_str_tuple(match_data.get("body_contains", ())),
        ),
        default=_to_bool(value.get("default", False)),
    )


def _require_int(value: Any, key: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{key} must be an integer >= {minimum}")
    return value


def _require_string(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ConfigError(f"{key} must be a nonempty string")
    return value


def _require_string_array(value: Any, key: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(part, str) or "\0" in part for part in value):
        raise ConfigError(f"{key} must be an array of strings")
    return list(value)


def _require_relative_path(value: Any, key: str) -> str:
    path = Path(_require_string(value, key))
    if path.anchor or ".." in path.parts:
        raise ConfigError(f"{key} must be relative to the repository and not contain '..'")
    return path.as_posix()


def _parse_rebase_publisher(value: Any) -> list[str]:
    argv = _require_string_array(value, "rebase_publisher")
    if argv:
        _require_string(argv[0], "rebase_publisher executable")
        if not Path(argv[0]).is_absolute():
            raise ConfigError("rebase_publisher must name an absolute trusted executable")
    return argv


def _parse_rebase_checks(value: Any) -> list[RebaseCheck]:
    if not isinstance(value, (list, tuple)):
        raise ConfigError("rebase_checks must be an array of tables")
    checks: list[RebaseCheck] = []
    names: set[tuple[Path, str]] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise ConfigError("rebase_checks must be an array of tables")
        name = _require_string(item.get("name"), "rebase_checks.name")
        key = f"rebase_checks[{name}]"
        unknown = item.keys() - {"name", "repo", "paths", "argv", "cwd", "timeout"}
        if unknown:
            raise ConfigError(f"{key} contains unknown fields: {', '.join(sorted(unknown))}")
        repo = Path(_require_string(item.get("repo"), f"{key}.repo")).expanduser()
        if not repo.is_absolute():
            raise ConfigError(f"{key}.repo must be an absolute path to the live repository")
        if (repo, name) in names:
            raise ConfigError(f"{key} is registered twice for {repo}")
        names.add((repo, name))
        paths = _require_string_array(item.get("paths"), f"{key}.paths")
        if not paths:
            raise ConfigError(f"{key}.paths must contain at least one path prefix")
        argv = _require_string_array(item.get("argv"), f"{key}.argv")
        _require_string(argv[0] if argv else None, f"{key}.argv executable")
        checks.append(
            RebaseCheck(
                repo=repo,
                name=name,
                paths=tuple(_require_relative_path(path, f"{key}.paths") for path in paths),
                argv=tuple(argv),
                cwd=_require_relative_path(item.get("cwd", "."), f"{key}.cwd"),
                timeout=_require_int(item.get("timeout", 60), f"{key}.timeout", 1),
            )
        )
    return checks


_FIELD_COERCERS = {
    "api_base_url": _to_str,
    "api_key": _to_optional_str,
    "request_timeout_secs": _to_int,
    "connect_timeout_secs": _to_int,
    "disable_git_background_features": _to_bool,
    "summary_guideline": _to_int,
    "summary_soft_limit": _to_int,
    "summary_hard_limit": _to_int,
    "max_retries": _to_int,
    "initial_backoff_ms": _to_int,
    "auto_fast_threshold_lines": _to_int,
    "max_diff_length": _to_int,
    "max_diff_tokens": _to_int,
    "wide_change_threshold": _to_float,
    "analysis_model": _to_str,
    "summary_model": _to_str,
    "map_model": _to_str,
    "fast_model": _to_str,
    "rebase_worker_model": lambda value: _to_optional_str(value) or "",
    "rebase_oracle_model": lambda value: _to_optional_str(value) or "",
    "rebase_parallelism": lambda value: _require_int(value, "rebase_parallelism", 1),
    "rebase_judge_min_files": lambda value: _require_int(value, "rebase_judge_min_files", 0),
    "rebase_drivers": parse_rebase_drivers,
    "rebase_checks": _parse_rebase_checks,
    "rebase_publisher": _parse_rebase_publisher,
    "legacy_model": _to_optional_str,
    "excluded_files": _to_str_list,
    "low_priority_extensions": _to_str_list,
    "max_detail_tokens": _to_int,
    "wide_change_abstract": _to_bool,
    "exclude_old_message": _to_bool,
    "gpg_sign": _to_bool,
    "signoff": _to_bool,
    "classifier_hint": _to_str,
    "changelog_enabled": _to_bool,
    "changelog_revise": _to_bool,
    "reasoning_effort": _to_optional_str,
    "map_reduce_enabled": _to_bool,
    "map_reduce_threshold": _to_int,
    "map_batch_token_budget": _to_int,
    "cache_enabled": _to_bool,
    "cache_ttl_days": _to_int,
    "cache_dir": _to_optional_str,
    "prompts_dir": _to_str,
    "judgment_enabled": _to_bool,
    "judgment_api_key": _to_optional_str,
    "judgment_base_url": _to_str,
    "judgment_model": _to_str,
    "mechanical_hunk_threshold": _to_float,
    "mechanical_prune_min_tokens": _to_int,
    "mechanical_prune_min_model_rate": _to_float,
    "mechanical_kind_hints": _to_bool,
    "changelog_gate_threshold": _to_float,
    "changelog_gate_min_tokens": _to_int,
    "changelog_duplicate_threshold": _to_float,
}

__all__ = [
    "CommitConfig",
    "RebaseCheck",
    "DEFAULT_API_BASE_URL",
    "DEFAULT_ANALYSIS_MODEL",
    "DEFAULT_SUMMARY_MODEL",
    "DEFAULT_EXCLUDED_FILES",
    "DEFAULT_JUDGMENT_BASE_URL",
    "DEFAULT_JUDGMENT_MODEL",
    "DEFAULT_LOW_PRIORITY_EXTENSIONS",
    "default_config_path",
]
