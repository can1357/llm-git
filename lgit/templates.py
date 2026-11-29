"""Prompt template loading and rendering helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import Environment

from .errors import ConfigError

if TYPE_CHECKING:
    from .models import ChangelogContext

USER_SEPARATOR_MARKER = "<!-- USER -->"
PROMPT_CATEGORIES = (
    "analysis",
    "summary",
    "changelog",
    "map",
    "reduce",
    "fast",
    "summary-rewrite",
    "compose-intent",
    "compose-bind",
    "rebase-worker",
    "rebase-oracle",
    "rebase-endpoint",
    "synthesis",
)

_ENV = Environment(autoescape=False, keep_trailing_newline=True)


@dataclass(frozen=True, slots=True)
class PromptParts:
    """Rendered prompt split into static system text and rendered user text."""

    system: str
    user: str


@dataclass(frozen=True, slots=True)
class AnalysisParams:
    """Parameters for rendering the analysis prompt."""

    stat: str = ""
    diff: str = ""
    scope_candidates: str = ""
    recent_commits: str | None = None
    common_scopes: str | None = None
    types_description: str | None = None
    project_context: str | None = None


@dataclass(frozen=True, slots=True)
class MapFile:
    """One file diff passed to the map prompt."""

    path: str
    diff: str


@dataclass(frozen=True, slots=True)
class ComposeIntentPromptParams:
    """Parameters for rendering the compose-intent prompt."""

    max_commits: int = 1
    stat: str = ""
    snapshot_summary: str = ""
    planning_targets: str = ""
    planning_notes: str = ""
    split_bias: str = ""
    types_description: str | None = None


@dataclass(frozen=True, slots=True)
class ComposeBindPromptParams:
    """Parameters for rendering the compose-bind prompt."""

    groups: str = ""
    ambiguous_files: str = ""


@dataclass(frozen=True, slots=True)
class FastPromptParams:
    """Parameters for rendering the fast-mode prompt."""

    stat: str = ""
    diff: str = ""
    scope_candidates: str = ""
    user_context: str | None = None
    types_description: str | None = None


@dataclass(frozen=True, slots=True)
class SynthesisParams:
    """Parameters for shared commit-analysis and changelog-evidence generation."""

    stat: str = ""
    diff: str = ""
    observations: str = ""
    changed_files: tuple[str, ...] = ()
    evidence_limits: str = ""
    boundaries: tuple[ChangelogContext, ...] = ()
    scope_candidates: str = ""
    user_context: str | None = None
    recent_commits: str | None = None
    common_scopes: str | None = None
    types_description: str | None = None
    project_context: str | None = None
    fast: bool = False


_PROMPTS_DIR: Path | None = None


def set_prompts_dir(path: Path | None) -> None:
    """Set the explicit prompt-override directory (config ``prompts_dir``); ``None`` uses packaged prompts only."""
    global _PROMPTS_DIR
    _PROMPTS_DIR = path


def has_prompt_override(category: str, prompts_dir: Path | None = None) -> bool:
    """Return whether the active or explicitly supplied prompt directory overrides ``category``."""

    if category not in PROMPT_CATEGORIES:
        raise ConfigError(f"Unknown prompt category {category!r}")
    directory = prompts_dir if prompts_dir is not None else _PROMPTS_DIR
    return directory is not None and directory.joinpath(f"{category}.md").is_file()


def split_prompt_template(template_content: str) -> tuple[str | None, str]:
    """Split a prompt into optional system text and templated user text."""
    separator = _find_user_separator(template_content)
    if separator is None:
        return None, template_content
    system_end, user_start = separator
    return template_content[:system_end], template_content[user_start:]


def render_prompt_parts(
    template_name: str,
    template_content: str,
    context: Mapping[str, Any],
) -> PromptParts:
    """Render one prompt while enforcing a static system section."""
    system_template, user_template = split_prompt_template(template_content)
    system = ""
    if system_template is not None:
        _ensure_static_system_prompt(system_template, template_name)
        system = system_template.strip()
    try:
        rendered_user = _ENV.from_string(user_template).render(**context)
    except Exception as exc:  # jinja2 has several template-specific subclasses.
        raise ConfigError(f"Failed to render {template_name} prompt template: {exc}") from exc
    return PromptParts(system=system, user=rendered_user.strip())


def render_analysis_prompt(params: AnalysisParams | None = None, **kwargs: Any) -> PromptParts:
    """Render the analysis prompt."""
    p = params if params is not None else AnalysisParams(**kwargs)
    template_content = load_template_file("analysis")
    context = {
        "stat": p.stat,
        "diff": p.diff,
        "scope_candidates": p.scope_candidates,
        "recent_commits": p.recent_commits,
        "common_scopes": p.common_scopes,
        "types_description": p.types_description,
        "project_context": p.project_context,
    }
    return render_prompt_parts("analysis.md", template_content, context)


def render_summary_prompt(
    commit_type: str,
    scope: str,
    chars: str,
    details: str,
    stat: str,
    user_context: str | None = None,
) -> PromptParts:
    """Render the summary prompt."""
    template_content = load_template_file("summary")
    context = {
        "commit_type": commit_type,
        "scope": scope,
        "chars": chars,
        "details": details,
        "stat": stat,
        "user_context": user_context,
    }
    return render_prompt_parts("summary.md", template_content, context)


def render_summary_rewrite_prompt(commit_type: str, chars: str, draft: str, rejection: str) -> PromptParts:
    """Render the summary-rewrite prompt that minimally edits a rejected draft into compliance."""
    template_content = load_template_file("summary-rewrite")
    context = {"commit_type": commit_type, "chars": chars, "draft": draft, "rejection": rejection}
    return render_prompt_parts("summary-rewrite.md", template_content, context)


def render_changelog_prompt(
    changelog_path: str,
    is_package_changelog: bool,
    stat: str,
    diff: str,
    existing_entries: str | None = None,
    authored_entries: str | None = None,
    can_revise: bool = False,
    observations: str | None = None,
) -> PromptParts:
    """Render the changelog prompt, selecting its bounded reconciliation variant.

    ``observations`` (per-file change summaries markdown) replaces the raw diff
    in the rendered user prompt when provided.
    """

    template_content = load_template_file("changelog")
    context = {
        "changelog_path": changelog_path,
        "is_package_changelog": is_package_changelog,
        "stat": stat,
        "diff": diff,
        "existing_entries": existing_entries,
        "authored_entries": authored_entries,
        "can_revise": can_revise,
        "observations": observations,
    }
    system_template, user_template = split_prompt_template(template_content)
    if system_template is None:
        return render_prompt_parts("changelog.md", template_content, context)

    static_system = system_template
    for tag in ("{% if can_revise %}", "{% else %}", "{% endif %}"):
        static_system = static_system.replace(tag, "")
    _ensure_static_system_prompt(static_system, "changelog.md")
    try:
        system = _ENV.from_string(system_template).render(can_revise=can_revise)
        user = _ENV.from_string(user_template).render(**context)
    except Exception as exc:  # jinja2 has several template-specific subclasses.
        raise ConfigError(f"Failed to render changelog.md prompt template: {exc}") from exc
    return PromptParts(system=system.strip(), user=user.strip())


def render_map_prompt(
    files: Iterable[MapFile | Mapping[str, str]],
    context_header: str = "",
) -> PromptParts:
    """Render the map prompt for batched file-observation extraction."""
    template_content = load_template_file("map")
    context = {
        "files": [_mapping_for_file(file) for file in files],
        "context_header": context_header,
    }
    return render_prompt_parts("map.md", template_content, context)


def render_reduce_prompt(
    observations: str,
    stat: str,
    scope_candidates: str,
    types_description: str | None = None,
) -> PromptParts:
    """Render the reduce prompt for synthesizing map observations."""
    template_content = load_template_file("reduce")
    context = {
        "observations": observations,
        "stat": stat,
        "scope_candidates": scope_candidates,
        "types_description": types_description,
    }
    return render_prompt_parts("reduce.md", template_content, context)


def render_fast_prompt(params: FastPromptParams | None = None, **kwargs: Any) -> PromptParts:
    """Render the fast-mode single-call prompt."""
    p = params if params is not None else FastPromptParams(**kwargs)
    template_content = load_template_file("fast")
    context = {
        "stat": p.stat,
        "diff": p.diff,
        "scope_candidates": p.scope_candidates,
        "user_context": p.user_context,
        "types_description": p.types_description,
    }
    return render_prompt_parts("fast.md", template_content, context)


def render_synthesis_prompt(
    params: SynthesisParams | None = None,
    *,
    prompts_dir: Path | None = None,
    **kwargs: Any,
) -> PromptParts:
    """Render shared commit-analysis and boundary-specific changelog generation."""

    p = params if params is not None else SynthesisParams(**kwargs)
    template_content = load_template_file("synthesis", prompts_dir=prompts_dir)
    context = {
        "stat": p.stat,
        "diff": p.diff,
        "observations": p.observations,
        "changed_files": p.changed_files,
        "evidence_limits": p.evidence_limits,
        "boundaries": p.boundaries,
        "scope_candidates": p.scope_candidates,
        "user_context": p.user_context,
        "recent_commits": p.recent_commits,
        "common_scopes": p.common_scopes,
        "types_description": p.types_description,
        "project_context": p.project_context,
        "fast": p.fast,
    }
    return render_prompt_parts("synthesis.md", template_content, context)


def render_compose_intent_prompt(
    params: ComposeIntentPromptParams | None = None,
    **kwargs: Any,
) -> PromptParts:
    """Render the compose-intent planning prompt."""
    p = params if params is not None else ComposeIntentPromptParams(**kwargs)
    template_content = load_template_file("compose-intent")
    context = {
        "max_commits": p.max_commits,
        "stat": p.stat,
        "snapshot_summary": p.snapshot_summary,
        "planning_targets": p.planning_targets,
        "planning_notes": p.planning_notes,
        "split_bias": p.split_bias,
        "types_description": p.types_description,
    }
    return render_prompt_parts("compose-intent.md", template_content, context)


def render_compose_bind_prompt(
    params: ComposeBindPromptParams | None = None,
    **kwargs: Any,
) -> PromptParts:
    """Render the compose-bind hunk-assignment prompt."""
    p = params if params is not None else ComposeBindPromptParams(**kwargs)
    template_content = load_template_file("compose-bind")
    context = {"groups": p.groups, "ambiguous_files": p.ambiguous_files}
    return render_prompt_parts("compose-bind.md", template_content, context)


def render_rebase_prompt(category: str, request: str, *, prompts_dir: Path | None = None) -> PromptParts:
    """Render a rebase request's changing portion separately from its wire-level cached prefix."""
    template_content = load_template_file(category, prompts_dir=prompts_dir)
    return render_prompt_parts(f"{category}.md", template_content, {"request": request})


def load_template_file(category: str, *, prompts_dir: Path | None = None) -> str:
    """Load a prompt from an explicit or configured override directory, else the packaged resource."""

    if category not in PROMPT_CATEGORIES:
        raise ConfigError(f"Unknown prompt category {category!r}")
    override_dir = prompts_dir if prompts_dir is not None else _PROMPTS_DIR
    if override_dir is not None:
        user_template = override_dir.joinpath(f"{category}.md")
        if user_template.exists():
            try:
                return user_template.read_text(encoding="utf-8")
            except OSError as exc:
                raise ConfigError(f"Failed to read template file {user_template}: {exc}") from exc

    resource = resources.files("lgit.resources").joinpath("prompts", f"{category}.md")
    if resource.is_file():
        try:
            return resource.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Failed to read package template {category}.md: {exc}") from exc
    raise ConfigError(f"Template {category!r} not found as user override or package resource")


def _find_user_separator(content: str) -> tuple[int, int] | None:
    marker_pos = content.find(USER_SEPARATOR_MARKER)
    if marker_pos == -1:
        return None
    if marker_pos >= 2 and content[marker_pos - 2 : marker_pos] == "\r\n":
        system_end = marker_pos - 2
    elif marker_pos >= 1 and content[marker_pos - 1 : marker_pos] == "\n":
        system_end = marker_pos - 1
    else:
        system_end = marker_pos
    after_marker = marker_pos + len(USER_SEPARATOR_MARKER)
    if content[after_marker : after_marker + 2] == "\r\n":
        user_start = after_marker + 2
    elif content[after_marker : after_marker + 1] == "\n":
        user_start = after_marker + 1
    else:
        user_start = after_marker
    return system_end, user_start


def _ensure_static_system_prompt(system_template: str, template_name: str) -> None:
    if "{{" in system_template or "{%" in system_template or "{#" in system_template:
        raise ConfigError(
            f"Template {template_name!r} contains dynamic tags in system section. "
            f"Move interpolated content below {USER_SEPARATOR_MARKER}."
        )


def _mapping_for_file(file: MapFile | Mapping[str, str]) -> Mapping[str, str]:
    if isinstance(file, MapFile):
        return {"path": file.path, "diff": file.diff}
    return file


__all__ = [
    "USER_SEPARATOR_MARKER",
    "PROMPT_CATEGORIES",
    "PromptParts",
    "AnalysisParams",
    "MapFile",
    "ComposeIntentPromptParams",
    "ComposeBindPromptParams",
    "FastPromptParams",
    "SynthesisParams",
    "set_prompts_dir",
    "has_prompt_override",
    "split_prompt_template",
    "render_prompt_parts",
    "load_template_file",
    "render_analysis_prompt",
    "render_summary_prompt",
    "render_summary_rewrite_prompt",
    "render_changelog_prompt",
    "render_map_prompt",
    "render_reduce_prompt",
    "render_fast_prompt",
    "render_synthesis_prompt",
    "render_compose_intent_prompt",
    "render_compose_bind_prompt",
    "render_rebase_prompt",
]
