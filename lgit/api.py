"""Async LLM API client and conventional-commit generation helpers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

import httpx
from jinja2 import Template

from . import cache as llm_cache
from . import pricing, profile, style
from .diffing import condense_stat
from .errors import ApiContextLengthExceeded, ApiError, LgitError
from .markdown_output import (
    analysis_from_mapping,
    fallback_summary,
    parse_changelog_response,
    parse_compose_binding_markdown,
    parse_compose_intent_markdown,
    parse_conventional_analysis_markdown,
    parse_fast_commit_markdown,
    parse_summary_markdown,
)
from .markdown_output import (
    strip_type_prefix as strip_markdown_type_prefix,
)
from .models import (
    CommitSummary,
    ConventionalAnalysis,
    ConventionalCommit,
    ResolvedApiMode,
    resolve_model_chain,
    resolve_model_name,
)
from .normalization import post_process_commit_message
from .validation import is_past_tense_first_word, repair_summary_tense, validate_summary_quality

if TYPE_CHECKING:
    from .config import CommitConfig

ANTHROPIC_REQUIRED_MAX_TOKENS = 16_384
_CONTEXT_LENGTH_MARKERS = (
    "context_length_exceeded",
    "context window",
    "maximum context length",
    "exceeds the context",
    "input exceeds",
    "prompt is too long",
    "too many tokens",
)
_JSON_CACHE_PREFIX = "\x00json:"
_ONESHOT_CLIENT: ContextVar[httpx.AsyncClient | None] = ContextVar("oneshot_client", default=None)


class OneShotSource(StrEnum):
    """Origin of a parsed one-shot response."""

    OUTPUT_JSON_PARSE = "output_json_parse"
    PLAIN_TEXT_CONTENT = "plain_text_content"
    CACHE = "cache"


@dataclass(frozen=True, slots=True)
class OneShotDebug:
    """Optional raw request/response debug output target."""

    dir: str | Path | None = None
    prefix: str | None = None
    name: str = "oneshot"


@dataclass(frozen=True, slots=True)
class OneShotSpec:
    """Complete description of a single markdown LLM request."""

    operation: str
    model: str | None = None
    prompt_family: str = "custom"
    system_prompt: str = ""
    user_prompt: str = ""
    tool_name: str = "create_response"
    progress_label: str | None = None
    debug: OneShotDebug | Mapping[str, Any] | str | Path | None = None
    cacheable: bool = True
    user_prefix: str = ""
    timeout_secs: float | None = None
    strict_json: bool = False
    cache_validator: Callable[[OneShotResponse], bool] | None = None


@dataclass(frozen=True, slots=True)
class OneShotResponse:
    """Parsed output and metadata from a one-shot LLM request."""

    output: Any
    source: OneShotSource
    text_content: str | None = None
    stop_reason: str | None = None


@asynccontextmanager
async def oneshot_pool(config: CommitConfig, *, parallelism: int) -> AsyncIterator[None]:
    """Share transport across a bounded operation and initialize its cache only on first use."""
    if _ONESHOT_CLIENT.get() is not None:
        yield
        return
    async with httpx.AsyncClient(
        timeout=_oneshot_timeout(config),
        limits=httpx.Limits(max_connections=parallelism, max_keepalive_connections=parallelism),
    ) as client:
        token = _ONESHOT_CLIENT.set(client)
        try:
            yield
        finally:
            _ONESHOT_CLIENT.reset(token)


async def run_oneshot(
    config: CommitConfig,
    prompt: str | OneShotSpec | Mapping[str, Any] | None = None,
    *,
    spec: OneShotSpec | Mapping[str, Any] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    tool_name: str | None = None,
    operation: str | None = None,
    prompt_family: str = "custom",
    debug_label: str | None = None,
    debug: OneShotDebug | Mapping[str, Any] | str | Path | None = None,
    cache: bool = True,
    cacheable: bool | None = None,
    **_: Any,
) -> Any:
    """Run one markdown LLM request, returning parsed output or a ``OneShotResponse`` for specs."""

    return_response = isinstance(prompt, OneShotSpec) or spec is not None or isinstance(prompt, Mapping)
    built = _coerce_spec(
        prompt,
        spec=spec,
        system_prompt=system_prompt,
        model=model,
        tool_name=tool_name,
        operation=operation,
        prompt_family=prompt_family,
        debug_label=debug_label,
        debug=debug,
        cacheable=cache if cacheable is None else cacheable,
    )
    if not built.model:
        built = replace(built, model=resolve_model_name(config.analysis_model))
    if _ONESHOT_CLIENT.get() is not None and config.cache_enabled:
        llm_cache.LlmCache.init(config)
    response = await _run_oneshot_response(config, built)
    return response if return_response else response.output


async def generate_conventional_analysis(
    config: CommitConfig,
    stat: str,
    diff: str,
    scope_candidates: str = "",
    *,
    user_context: str | None = None,
    recent_commits: str | None = None,
    common_scopes: str | None = None,
    project_context: str | None = None,
    debug_output: str | Path | None = None,
    debug_prefix: str | None = None,
) -> ConventionalAnalysis:
    """Generate a structured conventional-commit analysis for a diff."""

    system_prompt, user_prompt = render_prompt(
        "analysis",
        {
            "project_context": project_context or "",
            "types_description": format_types_description(config),
            "stat": stat,
            "scope_candidates": scope_candidates,
            "common_scopes": common_scopes or "",
            "recent_commits": recent_commits or "",
            "diff": diff,
        },
    )
    if user_context:
        user_prompt = f"{user_prompt}\n\n<user_context>\n{user_context}\n</user_context>"
    type_enum = list(config.types) or ["chore"]
    spec = OneShotSpec(
        operation="analysis",
        model=resolve_model_name(config.analysis_model),
        prompt_family="analysis",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tool_name="create_conventional_analysis",
        progress_label="analysis",
        debug=OneShotDebug(debug_output, debug_prefix, "analysis") if debug_output else None,
        cacheable=True,
    )
    response = await _run_oneshot_response(config, spec)
    return _coerce_analysis(response.output, response.text_content, default_type=type_enum[0] if type_enum else "chore")


def strip_type_prefix(summary: str, commit_type: str | None = None, scope: str | None = None) -> str:
    """Strip Rust-equivalent conventional type prefixes from a summary."""

    if commit_type is None:
        return strip_markdown_type_prefix(summary)
    text = str(summary).strip()
    commit_type_lower = commit_type.lower()
    prefixes = []
    if scope:
        prefixes.append(f"{commit_type}({scope}): ")
    prefixes.append(f"{commit_type}: ")
    for prefix in prefixes:
        if text.lower().startswith(prefix.lower()):
            return text[len(prefix) :].strip()
    match = re.match(r"^([a-z][a-z0-9-]*)(?:\(([^)]*)\))?:\s+(.*)$", text, re.IGNORECASE)
    if match and match.group(1).lower() == commit_type_lower:
        return match.group(3).strip()
    return text


def summary_from_holistic_analysis(analysis: ConventionalAnalysis, config: CommitConfig, stat: str = "") -> str | None:
    """Reuse a compliant analysis summary, repairing tense; return None when a summary call is needed."""
    if not analysis.summary or not str(analysis.summary).strip():
        return None
    commit_type = str(analysis.commit_type)
    scope = None if analysis.scope is None else str(analysis.scope)
    draft = strip_type_prefix(str(analysis.summary).strip(), commit_type, scope).rstrip(" .")
    summary, _ = _accept_summary(draft, commit_type, stat)
    if summary is None:
        return None
    prefix = f"{commit_type}({scope}): " if scope else f"{commit_type}: "
    if len((prefix + summary).encode("utf-8")) > min(config.summary_soft_limit, config.summary_hard_limit):
        return None
    return summary


async def generate_summary_from_analysis(
    config: CommitConfig,
    analysis: ConventionalAnalysis,
    stat: str = "",
    *,
    user_context: str | None = None,
    debug_output: str | Path | None = None,
    debug_prefix: str | None = None,
) -> str:
    """Generate a concise summary from structured analysis details."""

    commit_type = str(analysis.commit_type)
    scope = None if analysis.scope is None else str(analysis.scope)
    prefix_len = len(commit_type) + 2 + (len(scope) + 2 if scope else 0)
    chars = max(20, config.summary_guideline - prefix_len)
    details = "\n".join(f"- {detail}" for detail in analysis.body_texts()) or f"- {analysis.summary or ''}"
    heading = strip_type_prefix(str(analysis.summary or ""), commit_type, scope).rstrip(" .")
    system_prompt, user_prompt = render_prompt(
        "summary",
        {
            "commit_type": commit_type,
            "scope": scope,
            "chars": chars,
            "user_context": user_context or "",
            "draft": heading,
            "details": details,
            "stat": condense_stat(stat, max_files=30),
        },
    )
    spec = OneShotSpec(
        operation="summary",
        model=resolve_model_name(config.summary_model),
        prompt_family="summary",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tool_name="create_commit_summary",
        progress_label="summary",
        debug=OneShotDebug(debug_output, debug_prefix, "summary") if debug_output else None,
        cacheable=True,
    )
    try:
        response = await _run_oneshot_response(config, spec)
        summary = _summary_from_output(response.output, response.text_content)
    except Exception:
        summary = ""
    chosen = ""
    draft = ""
    draft_rejection = ""
    for raw in (summary, "" if analysis.summary is None else str(analysis.summary)):
        candidate = strip_type_prefix(raw).strip()
        if not candidate:
            continue
        accepted, rejection = _accept_summary(candidate, commit_type, stat)
        if accepted:
            chosen = accepted
            break
        if not draft:
            draft, draft_rejection = candidate, rejection or ""
    if not chosen and draft:
        chosen = await _rewrite_summary_for_compliance(config, spec, draft, draft_rejection, commit_type, chars, stat)
    if not chosen:
        chosen = _fallback_summary_for_commit(stat, analysis.body_texts(), commit_type, config.summary_hard_limit)
    return chosen[: config.summary_hard_limit].rstrip(" .")


async def generate_analysis_with_map_reduce(
    config: CommitConfig, stat: str, diff: str, scope_candidates: str = "", **kwargs: Any
) -> ConventionalAnalysis:
    """Generate analysis directly or through map-reduce for large diffs.

    ``on_observations`` (keyword) is forwarded to :func:`lgit.map_reduce.run_map_reduce`
    and fires only when the map-reduce path is taken.
    """

    from .map_reduce import run_map_reduce, should_use_map_reduce
    from .tokens import create_token_counter

    counter = kwargs.pop("counter", None) or create_token_counter(config)
    on_observations = kwargs.pop("on_observations", None)
    if should_use_map_reduce(diff, config, counter):
        count_sync = getattr(counter, "count_sync", None)
        token_count = int(count_sync(diff)) if callable(count_sync) else max(1, len(diff) // 4)
        style.print_info(f"Large diff detected ({token_count} tokens), using map-reduce...")
        return await run_map_reduce(
            config,
            stat,
            diff,
            scope_candidates,
            model_name=kwargs.get("model_name"),
            counter=counter,
            on_observations=on_observations,
        )
    return await generate_conventional_analysis(config, stat, diff, scope_candidates, **kwargs)


async def generate_fast_commit(
    config: CommitConfig,
    stat: str,
    diff: str,
    scope_candidates: str = "",
    *,
    user_context: str | None = None,
    debug_output: str | Path | None = None,
    debug_prefix: str | None = None,
) -> ConventionalCommit:
    """Generate a complete conventional commit in one model call."""

    system_prompt, user_prompt = render_prompt(
        "fast",
        {
            "stat": stat,
            "diff": diff,
            "scope_candidates": scope_candidates,
            "user_context": user_context or "",
            "types_description": format_types_description(config),
        },
    )
    type_enum = list(config.types) or ["chore"]
    spec = OneShotSpec(
        operation="fast",
        model=resolve_model_name(config.analysis_model),
        prompt_family="fast",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tool_name="create_fast_commit",
        progress_label="fast",
        debug=OneShotDebug(debug_output, debug_prefix, "fast") if debug_output else None,
        cacheable=True,
    )
    response = await _run_oneshot_response(config, spec)
    commit = _coerce_fast_commit(
        response.output, response.text_content, default_type=type_enum[0] if type_enum else "chore"
    )
    return post_process_commit_message(commit, config)


def _fallback_summary_for_commit(stat: str, details: Iterable[str], commit_type: str, limit: int) -> str:
    details_list = [str(detail) for detail in details]
    candidate = fallback_summary(stat, details_list, limit=limit, commit_type=commit_type)
    if validate_summary_quality(candidate, commit_type, stat).ok:
        return candidate
    first_detail = details_list[0].strip().rstrip(".") if details_list else ""
    cleaned = first_detail or strip_type_prefix(candidate).strip()
    for variant in (commit_type, f"{commit_type}ed", f"{commit_type}d"):
        prefix = f"{variant.lower()} "
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(variant) :].strip()
            break
    verb = {
        "feat": "added",
        "fix": "fixed",
        "refactor": "restructured",
        "docs": "documented",
        "test": "tested",
        "perf": "optimized",
        "build": "updated",
        "ci": "updated",
        "chore": "updated",
        "style": "formatted",
        "revert": "reverted",
    }.get(commit_type, "changed")
    first_word = cleaned.split(maxsplit=1)[0] if cleaned else ""
    prefixed = cleaned if first_word and is_past_tense_first_word(first_word) else f"{verb} {cleaned or 'files'}"
    try:
        return str(CommitSummary.from_raw(prefixed, max_length=limit))
    except LgitError:
        return fallback_summary("", details_list, limit=limit, commit_type=commit_type)


def _accept_summary(candidate: str, commit_type: str, stat: str) -> tuple[str | None, str | None]:
    """Validate a summary candidate, mechanically repairing a leading present-tense verb first.

    Returns ``(accepted_summary, None)`` on success, else ``(None, rejection_reason)``.
    """

    report = validate_summary_quality(candidate, commit_type, stat)
    if report.ok:
        return candidate, None
    repaired = repair_summary_tense(candidate)
    if repaired is not None and validate_summary_quality(repaired, commit_type, stat).ok:
        return repaired, None
    return None, "; ".join(issue.message for issue in report.errors)


async def _rewrite_summary_for_compliance(
    config: CommitConfig,
    spec: OneShotSpec,
    draft: str,
    rejection: str,
    commit_type: str,
    chars: int,
    stat: str,
) -> str:
    """Ask the summary model to minimally rewrite a rejected draft into a compliant summary.

    A pure text-editing task with no diff, details, or stat context — much easier for a small
    model than regenerating the summary from scratch.
    """

    system_prompt, user_prompt = render_prompt(
        "summary-rewrite",
        {"commit_type": commit_type, "chars": chars, "draft": draft, "rejection": rejection},
    )
    retry_spec = replace(
        spec,
        operation="summary-rewrite",
        prompt_family="summary-rewrite",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        progress_label="summary rewrite",
    )
    try:
        response = await _run_oneshot_response(config, retry_spec)
        candidate = strip_type_prefix(_summary_from_output(response.output, response.text_content)).strip()
    except Exception:
        return ""
    if not candidate:
        return ""
    accepted, _ = _accept_summary(candidate, commit_type, stat)
    return accepted or ""


def render_prompt(family: str, context: Mapping[str, Any]) -> tuple[str, str]:
    """Render a prompt through ``lgit.templates`` with resource fallback."""

    try:
        from . import templates

        rendered = _render_with_template_helper(templates, family, context)
        if rendered is not None:
            return rendered
    except ImportError, AttributeError:
        pass
    template_text = resources.files("lgit.resources").joinpath("prompts", f"{family}.md").read_text(encoding="utf-8")
    system, user = _split_prompt(Template(template_text).render(**context))
    return system, user


def format_types_description(config: CommitConfig) -> str:
    """Format configured commit-type guidance for prompts."""

    lines: list[str] = []
    for name, type_config in (config.types or {}).items():
        description = getattr(type_config, "description", "")
        hint = getattr(type_config, "hint", "")
        line = f"- {name}: {description}".rstrip()
        if hint:
            line += f" ({hint})"
        lines.append(line)
    classifier_hint = str(config.classifier_hint or "").strip()
    if classifier_hint:
        lines.append(classifier_hint)
    return "\n".join(lines)


def encode_cache_payload(source: OneShotSource | str, output: Any, text_content: str | None = None) -> str | None:
    """Encode parsed output for stable cache storage."""

    if str(source) in {OneShotSource.PLAIN_TEXT_CONTENT.value, OneShotSource.OUTPUT_JSON_PARSE.value} and text_content:
        return text_content
    try:
        return _JSON_CACHE_PREFIX + json.dumps(output, ensure_ascii=False, separators=(",", ":"), default=_json_default)
    except TypeError:
        return None


def decode_cache_payload(tool_name: str, operation: str, stored: str) -> tuple[Any, str | None] | None:
    """Decode a cached payload using JSON first, then markdown/plain-text fallback."""

    is_raw = not stored.startswith(_JSON_CACHE_PREFIX)
    payload = stored if is_raw else stored.removeprefix(_JSON_CACHE_PREFIX)
    try:
        output = _parse_json_payload(payload)
    except json.JSONDecodeError, ValueError, TypeError:
        try:
            output = _parse_plain_text(tool_name, payload)
        except json.JSONDecodeError, ValueError, TypeError:
            return None
    if output is None:
        return None
    return output, payload if is_raw else None


async def _run_oneshot_response(config: CommitConfig, spec: OneShotSpec) -> OneShotResponse:
    """Run one request, walking the model chain when a model fails outright.

    Each candidate gets the full retry budget; a model that still fails — 5xx
    stream stalls or a context window that cannot hold the prompt — hands off to
    the next entry of the ``;``-separated chain instead of failing the whole run.
    A reply that arrives but cannot be parsed (a refusal, an answer left in
    ``reasoning_content``) hands off at once: resending the same request mostly
    replays it, so only the chain's last candidate retries it.
    """

    candidates = resolve_model_chain(spec.model or "")
    for idx, candidate in enumerate(candidates):
        try:
            return await _run_oneshot_attempt(
                config, replace(spec, model=candidate), retry_unparsed=idx == len(candidates) - 1
            )
        except (
            LgitError,
            httpx.TimeoutException,
            httpx.TransportError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
        ) as exc:
            if idx == len(candidates) - 1:
                raise
            fallback = candidates[idx + 1]
            reason = type(exc).__name__ if spec.strict_json else _fallback_reason(exc)
            style.warn(f"{spec.operation}: {candidate} failed ({reason}); falling back to {fallback}")
    raise LgitError(f"No model candidates configured for {spec.operation}")


def _fallback_reason(exc: Exception) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text if len(text) <= 160 else f"{text[:157]}..."


async def _run_oneshot_attempt(config: CommitConfig, spec: OneShotSpec, *, retry_unparsed: bool) -> OneShotResponse:
    mode = _resolved_mode(config, spec.model or "")
    cache_entry = _build_cache_entry(config, spec)
    if cache_entry is not None:
        cache_obj, key = cache_entry
        entry = cache_obj.get_entry(key)
        if entry is not None:
            decoded = decode_cache_payload(spec.tool_name, spec.operation, entry.response)
            if decoded is not None:
                output, text = decoded
                cached = OneShotResponse(output=output, source=OneShotSource.CACHE, text_content=text)
                if spec.cache_validator is None or spec.cache_validator(cached):
                    pricing.record_saved(entry.cost_usd)
                    profile.print_llm_progress(lambda: f"cache hit {spec.operation} ({spec.model})")
                    return cached

    attempts = max(1, config.max_retries)
    request_json = ""
    response_text = ""
    last_error: Exception | None = None
    last_retry_from_error = False
    for attempt in range(1, attempts + 1):
        replied = False
        try:
            request, response_text, cost = await _send_oneshot(config, spec, mode)
            request_json = json.dumps(request, ensure_ascii=False, default=_json_default)
            if not response_text.strip():
                raise _RetryableResponse("empty response body")
            replied = True
            response = _parse_oneshot_response(
                mode, spec.tool_name, spec.operation, response_text, strict_json=spec.strict_json
            )
            if cache_entry is not None and (spec.cache_validator is None or spec.cache_validator(response)):
                payload = encode_cache_payload(response.source, response.output, response.text_content)
                if payload is not None:
                    cache_entry[0].put(cache_entry[1], spec.model or "", spec.operation, request_json, payload, cost)
            return response
        except ApiContextLengthExceeded:
            raise
        except _RetryableResponse as exc:
            last_error = exc
            last_retry_from_error = False
        except (
            httpx.TimeoutException,
            httpx.TransportError,
            LgitError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
        ) as exc:
            _record_failure(config, cache_entry, spec, request_json, response_text, exc)
            if replied and not retry_unparsed:
                raise
            last_error = exc
            last_retry_from_error = True
        if attempt < attempts:
            await asyncio.sleep(max(0, config.initial_backoff_ms) / 1000 * (2 ** (attempt - 1)))
    if last_retry_from_error and last_error is not None:
        raise last_error
    raise LgitError(f"Max retries exceeded for {spec.operation}: {last_error}")


async def _send_oneshot(
    config: CommitConfig, spec: OneShotSpec, mode: ResolvedApiMode
) -> tuple[dict[str, Any], str, float | None]:
    timeout = _oneshot_timeout(config, spec.timeout_secs)
    headers = {"content-type": "application/json"}
    api_key = config.api_key
    if mode == ResolvedApiMode.CHAT_COMPLETIONS:
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        request = _openai_request(config, spec)
        url = urljoin(config.api_base_url.rstrip("/") + "/", "chat/completions")
    else:
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["x-api-key"] = str(api_key)
            headers["authorization"] = f"Bearer {api_key}"
        if _anthropic_prompt_caching_enabled(config):
            headers["anthropic-beta"] = "prompt-caching-2024-07-31"
        request = _anthropic_request(config, spec)
        url = _anthropic_messages_url(config.api_base_url)
    _save_debug(spec.debug, "request", request)
    profile.print_llm_progress(lambda: f"query {spec.operation} model={spec.model}")
    start = time.monotonic()
    pool = _ONESHOT_CLIENT.get()

    async def post(client: httpx.AsyncClient) -> httpx.Response:
        reply = await client.post(url, headers=headers, json=request, timeout=timeout)
        if "response_format" in request and _unsupported_json_mode(reply):
            # Some otherwise compatible gateways don't implement JSON mode. Keep
            # the exact same prompt and strict validator on the unformatted call.
            _record_spend(spec, reply, reply.text, persist=config.cache_enabled)
            del request["response_format"]
            _save_debug(spec.debug, "request", request)
            return await client.post(url, headers=headers, json=request, timeout=timeout)
        return reply

    if pool is None:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await post(client)
    else:
        response = await post(pool)
    text = response.text
    cost = _record_spend(spec, response, text, persist=config.cache_enabled)
    profile.print_llm_progress(
        lambda: (
            f"response {spec.operation} status={response.status_code} elapsed={time.monotonic() - start:.2f}s size={len(text)}B"
        )
    )
    _save_debug_text(spec.debug, "response", text)
    if not response.is_success and _is_context_length_error(text):
        raise ApiContextLengthExceeded(
            operation=spec.operation, model=spec.model or "", status=response.status_code, body=text
        )
    if 500 <= response.status_code <= 599:
        raise _RetryableResponse(f"server error {response.status_code}: {text}")
    if not response.is_success:
        raise ApiError(status=response.status_code, body=text)
    return request, text, cost


def _oneshot_timeout(config: CommitConfig, cap: float | None = None) -> httpx.Timeout:
    timeout = float(config.request_timeout_secs)
    connect = float(config.connect_timeout_secs)
    return httpx.Timeout(
        timeout if cap is None else min(timeout, cap), connect=connect if cap is None else min(connect, cap)
    )


def _oneshot_user(spec: OneShotSpec) -> str:
    return f"{spec.user_prefix}\n\n{spec.user_prompt}" if spec.user_prefix else spec.user_prompt


def _record_spend(
    spec: OneShotSpec,
    response: httpx.Response,
    text: str,
    *,
    persist: bool = True,
) -> float | None:
    """Record token usage and cost for one real API response; returns the cost when known."""
    reported = _header_cost(response.headers.get("x-litellm-response-cost"))
    usage = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError, ValueError:
        payload = None
    if isinstance(payload, Mapping):
        usage = pricing.parse_usage(payload)
    if usage is None and reported is None:
        return None
    usage = usage or pricing.TokenUsage()
    cost = pricing.record_usage(spec.model or "", usage, reported)
    sink = llm_cache.LlmCache.instance() if persist else None
    if sink is not None:
        sink.record_usage(spec.model or "", spec.operation, usage, cost)
    return cost


def _header_cost(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _unsupported_json_mode(response: httpx.Response) -> bool:
    if response.status_code not in (400, 422):
        return False
    message = response.text.casefold()
    return "response_format" in message and any(
        term in message
        for term in (
            "unsupported",
            "not supported",
            "does not support",
            "unknown parameter",
            "unknown field",
            "unrecognized",
            "extra_forbidden",
        )
    )


def _openai_request(config: CommitConfig, spec: OneShotSpec) -> dict[str, Any]:
    messages = []
    if spec.system_prompt.strip():
        messages.append({"role": "system", "content": spec.system_prompt})
    messages.append({"role": "user", "content": _oneshot_user(spec)})
    request: dict[str, Any] = {"model": spec.model, "messages": messages}
    if spec.strict_json:
        request["response_format"] = {"type": "json_object"}
    if config.reasoning_effort:
        request["reasoning_effort"] = config.reasoning_effort
    prompt_cache_key = _openai_prompt_cache_key(config, spec)
    if prompt_cache_key:
        request["prompt_cache_key"] = prompt_cache_key
    return request


def _anthropic_request(config: CommitConfig, spec: OneShotSpec) -> dict[str, Any]:
    prompt_caching = _anthropic_prompt_caching_enabled(config)
    content = (
        [_anthropic_text(spec.user_prefix, True), _anthropic_text(f"\n\n{spec.user_prompt}", False)]
        if spec.user_prefix and prompt_caching
        else [_anthropic_text(_oneshot_user(spec), prompt_caching)]
    )
    request: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": ANTHROPIC_REQUIRED_MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
    }
    if spec.system_prompt.strip():
        request["system"] = [_anthropic_text(spec.system_prompt, prompt_caching and not spec.user_prefix)]
    return request


def _parse_oneshot_response(
    mode: ResolvedApiMode, tool_name: str, operation: str, response_text: str, *, strict_json: bool = False
) -> OneShotResponse:
    if mode == ResolvedApiMode.CHAT_COMPLETIONS:
        body = json.loads(response_text)
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LgitError(f"API returned empty response for {operation}")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LgitError(f"API returned an invalid message for {operation}")
        if refusal := message.get("refusal"):
            raise LgitError(f"Model refused {operation}: {refusal}")
        content = message.get("content")
        if content is None:
            raise LgitError(f"No {operation} found in API response")
        if not str(content).strip():
            raise _RetryableResponse("empty content")
        finish_reason = choices[0].get("finish_reason")
        if strict_json and finish_reason in ("length", "content_filter", "tool_calls"):
            return OneShotResponse(None, OneShotSource.PLAIN_TEXT_CONTENT, stop_reason=finish_reason)
        return _parse_content_fallback(tool_name, operation, str(content), strict_json=strict_json)

    text_content, stop_reason = _extract_anthropic_content(response_text)
    if not text_content.strip():
        raise _RetryableResponse("empty content")
    if strict_json and stop_reason in ("max_tokens", "refusal", "tool_use"):
        return OneShotResponse(None, OneShotSource.PLAIN_TEXT_CONTENT, stop_reason=stop_reason)
    response = _parse_content_fallback(tool_name, operation, text_content, strict_json=strict_json)
    return OneShotResponse(response.output, response.source, response.text_content, stop_reason)


def _parse_content_fallback(
    tool_name: str, operation: str, content: str, *, strict_json: bool = False
) -> OneShotResponse:
    if strict_json:
        # Typed operations distinguish an invalid model result from transport failure.
        if len(content) > 256_000:
            return OneShotResponse(None, OneShotSource.PLAIN_TEXT_CONTENT)
        candidate = content.strip()
        prefix, marker, frame = candidate.partition("```")
        if (
            marker
            and prefix
            and prefix.endswith("\n")
            and not any(char in prefix for char in "{}[]")
            and frame.lower().startswith("json\n")
            and frame.count("```") == 1
            and frame.endswith("```")
        ):
            # A single explicitly delimited final answer. Never search free
            # prose for executable JSON or choose between competing answers.
            candidate = marker + frame
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)```", candidate, re.IGNORECASE | re.DOTALL)
        try:
            value = json.loads(
                fenced[1] if fenced else candidate,
                object_pairs_hook=_strict_json_object,
                parse_constant=_reject_json_constant,
            )
        except ValueError, RecursionError:
            return OneShotResponse(None, OneShotSource.PLAIN_TEXT_CONTENT, content)
        return OneShotResponse(value, OneShotSource.OUTPUT_JSON_PARSE, content)
    try:
        return OneShotResponse(_parse_json_payload(content), OneShotSource.OUTPUT_JSON_PARSE, content)
    except (json.JSONDecodeError, ValueError, TypeError) as json_error:
        try:
            parsed = _parse_plain_text(tool_name, content)
        except (json.JSONDecodeError, ValueError, TypeError) as markdown_error:
            raise LgitError(f"Failed to parse {operation} plain-text fallback: {markdown_error}") from markdown_error
        if parsed is None:
            raise LgitError(f"Failed to parse {operation} content JSON: {json_error}") from json_error
        return OneShotResponse(parsed, OneShotSource.PLAIN_TEXT_CONTENT, content)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-JSON constant {value}")


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _parse_plain_text(tool_name: str, content: str) -> Any:
    text = _normalize_plain_text(content)
    if not text:
        return None
    if tool_name == "create_conventional_analysis":
        return _analysis_to_mapping(parse_conventional_analysis_markdown(text))
    if tool_name == "create_fast_commit":
        commit = parse_fast_commit_markdown(text)
        return {
            "type": str(commit.commit_type),
            "scope": None if commit.scope is None else str(commit.scope),
            "summary": str(commit.summary),
            "details": list(commit.body),
        }
    if tool_name == "create_file_observations":
        from .markdown_output import parse_file_observations_markdown

        return {"files": parse_file_observations_markdown(text)}
    if tool_name == "create_changelog_entries":
        return parse_changelog_response(text)
    if tool_name == "create_compose_intent_plan":
        return parse_compose_intent_markdown(text)
    if tool_name == "bind_compose_hunks":
        return parse_compose_binding_markdown(text)
    if tool_name == "create_commit_summary":
        return {"summary": parse_summary_markdown(text)}
    return None


def _parse_json_payload(text: str) -> Any:
    candidate = _extract_json_from_content(text)
    return json.loads(candidate)


def _extract_json_from_content(content: str) -> str:
    trimmed = _normalize_plain_text(content)
    if not trimmed:
        return trimmed

    start = trimmed.find("{")
    end = trimmed.rfind("}")
    if start >= 0 and end >= start:
        return trimmed[start : end + 1]
    start = trimmed.find("[")
    end = trimmed.rfind("]")
    if start >= 0 and end >= start:
        return trimmed[start : end + 1]
    return trimmed


def _normalize_plain_text(content: str) -> str:
    trimmed = content.strip()
    fenced = re.search(r"```(?:json|markdown|md)?\s*(.*?)```", trimmed, re.IGNORECASE | re.DOTALL)
    return fenced.group(1).strip() if fenced else trimmed


def _extract_anthropic_content(response_text: str) -> tuple[str, str | None]:
    value = json.loads(response_text)
    stop_reason = value.get("stop_reason")
    text_parts: list[str] = []
    for item in value.get("content") or []:
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            text_parts.append(item["text"])
    return "\n".join(text_parts), None if stop_reason is None else str(stop_reason)


def _coerce_spec(prompt: str | OneShotSpec | Mapping[str, Any] | None, **kwargs: Any) -> OneShotSpec:
    spec = kwargs.pop("spec", None)
    if isinstance(spec, OneShotSpec):
        return spec
    if isinstance(prompt, OneShotSpec):
        return prompt
    if spec is None and isinstance(prompt, Mapping):
        spec = prompt
    if isinstance(spec, Mapping):
        values = dict(spec)
        if "cache" in values and "cacheable" not in values:
            values["cacheable"] = values.pop("cache")
        return OneShotSpec(**{key: value for key, value in values.items() if key in OneShotSpec.__dataclass_fields__})
    tool_name = kwargs["tool_name"] or "create_response"
    operation = kwargs["operation"] or tool_name
    return OneShotSpec(
        operation=operation,
        model=resolve_model_name(str(kwargs["model"] or "")) if kwargs["model"] else None,
        prompt_family=kwargs["prompt_family"],
        system_prompt=kwargs["system_prompt"] or "",
        user_prompt=str(prompt or ""),
        tool_name=tool_name,
        progress_label=operation,
        debug=_coerce_debug(kwargs["debug"], kwargs["debug_label"] or operation),
        cacheable=bool(kwargs["cacheable"]),
    )


def _coerce_debug(debug: OneShotDebug | Mapping[str, Any] | str | Path | None, name: str) -> OneShotDebug | None:
    if debug is None:
        return None
    if isinstance(debug, OneShotDebug):
        return debug
    if isinstance(debug, Mapping):
        return OneShotDebug(**debug)
    return OneShotDebug(debug, None, name)


def _resolved_mode(config: CommitConfig, model: str) -> ResolvedApiMode:
    return config.resolve_api_mode(model)


def _build_cache_entry(config: CommitConfig, spec: OneShotSpec) -> tuple[Any, str] | None:
    if not spec.cacheable or (_ONESHOT_CLIENT.get() is not None and not config.cache_enabled):
        return None
    cache_obj = llm_cache.LlmCache.instance()
    if cache_obj is None:
        return None
    mode = str(_resolved_mode(config, spec.model or ""))
    if spec.strict_json:
        mode = f"{mode}:strict-json:{config.api_base_url.rstrip('/')}"
    key = llm_cache.compute_key(
        llm_cache.CacheMaterial(
            operation=spec.operation,
            model=spec.model or "",
            tool_name=spec.tool_name,
            system_prompt=spec.system_prompt,
            user_prompt=_oneshot_user(spec),
            api_mode=mode,
            reasoning_effort=config.reasoning_effort,
        )
    )
    return cache_obj, key


def _record_failure(
    config: CommitConfig,
    cache_entry: tuple[Any, str] | None,
    spec: OneShotSpec,
    request: str,
    response: str,
    error: Exception,
) -> None:
    sink = llm_cache.LlmCache.instance() if config.cache_enabled else None
    if sink is None and cache_entry is not None:
        sink = cache_entry[0]
    if sink is not None:
        sink.put_failure(
            cache_entry[1] if cache_entry else "", spec.model or "", spec.operation, request, response, str(error)
        )


def _anthropic_text(text: str, cache: bool) -> dict[str, Any]:
    content: dict[str, Any] = {"type": "text", "text": text}
    if cache:
        content["cache_control"] = {"type": "ephemeral"}
    return content


def _anthropic_prompt_caching_enabled(config: CommitConfig) -> bool:
    return urlsplit(config.api_base_url).hostname == "api.anthropic.com"


def _anthropic_messages_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    return f"{trimmed}/messages" if trimmed.endswith("/v1") else f"{trimmed}/v1/messages"


def _openai_prompt_cache_key(config: CommitConfig, spec: OneShotSpec) -> str | None:
    if not spec.system_prompt.strip() or urlsplit(config.api_base_url).hostname != "api.openai.com":
        return None
    if spec.user_prefix:
        digest = sha256(f"{spec.model}\n{spec.system_prompt}\n{spec.user_prefix}".encode()).hexdigest()
        return f"lgit:{digest[:58]}"
    return f"llm-git:v1:{spec.model}:{spec.prompt_family}"


def _is_context_length_error(body: str) -> bool:
    lower = body.lower()
    return any(marker in lower for marker in _CONTEXT_LENGTH_MARKERS)


def _save_debug(debug: OneShotDebug | Mapping[str, Any] | str | Path | None, phase: str, value: Any) -> None:
    if debug is None:
        return
    _save_debug_text(debug, phase, json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _save_debug_text(debug: OneShotDebug | Mapping[str, Any] | str | Path | None, phase: str, text: str) -> None:
    debug_obj = _coerce_debug(debug, "oneshot")
    if debug_obj is None or debug_obj.dir is None:
        return
    directory = Path(debug_obj.dir)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{debug_obj.prefix}_" if debug_obj.prefix else ""
    path = directory / f"{prefix}{debug_obj.name}_{phase}.json"
    path.write_text(text, encoding="utf-8")


def _render_with_template_helper(templates: Any, family: str, context: Mapping[str, Any]) -> tuple[str, str] | None:
    helper = getattr(templates, f"render_{family.replace('-', '_')}_prompt", None)
    if not callable(helper):
        return None
    match family:
        case "analysis" | "fast":
            parts = helper(**dict(context))
        case "summary":
            parts = helper(
                str(context.get("commit_type", "")),
                str(context.get("scope") or ""),
                str(context.get("chars", "")),
                str(context.get("details", "")),
                str(context.get("stat", "")),
                context.get("user_context"),
            )
        case "summary-rewrite":
            parts = helper(
                str(context.get("commit_type", "")),
                str(context.get("chars", "")),
                str(context.get("draft", "")),
                str(context.get("rejection", "")),
            )
        case "map":
            parts = helper(context.get("files", ()), str(context.get("context_header", "")))
        case "reduce":
            parts = helper(
                str(context.get("observations", "")),
                str(context.get("stat", "")),
                str(context.get("scope_candidates", "")),
                context.get("types_description"),
            )
        case _:
            return None
    return str(parts.system), str(parts.user)


def _split_prompt(text: str) -> tuple[str, str]:
    marker = "<!-- USER -->"
    if marker in text:
        system, user = text.split(marker, 1)
        return system.strip(), user.strip()
    return text.strip(), ""


def _coerce_analysis(output: Any, text_content: str | None, *, default_type: str) -> ConventionalAnalysis:
    if isinstance(output, ConventionalAnalysis):
        return output
    if isinstance(output, Mapping):
        return analysis_from_mapping(output, default_type=default_type)
    if text_content:
        return parse_conventional_analysis_markdown(text_content, default_type=default_type)
    return parse_conventional_analysis_markdown(str(output), default_type=default_type)


def _summary_from_output(output: Any, text_content: str | None) -> str:
    if isinstance(output, Mapping):
        value = output.get("summary")
        if value:
            return strip_type_prefix(str(value))
    if isinstance(output, str):
        return parse_summary_markdown(output)
    return parse_summary_markdown(text_content or "")


def _coerce_fast_commit(output: Any, text_content: str | None, *, default_type: str) -> ConventionalCommit:
    if isinstance(output, ConventionalCommit):
        return output
    if isinstance(output, Mapping):
        analysis = analysis_from_mapping(output, default_type=default_type)
        return ConventionalCommit.from_raw(
            commit_type=str(analysis.commit_type),
            scope=None if analysis.scope is None else str(analysis.scope),
            summary=analysis.summary
            or fallback_summary(details=analysis.body_texts(), commit_type=str(analysis.commit_type)),
            body=analysis.body_texts(),
        )
    if text_content:
        return parse_fast_commit_markdown(text_content, default_type=default_type)
    return parse_fast_commit_markdown(str(output), default_type=default_type)


def _analysis_to_mapping(analysis: ConventionalAnalysis) -> dict[str, Any]:
    return {
        "type": str(analysis.commit_type),
        "scope": None if analysis.scope is None else str(analysis.scope),
        "summary": analysis.summary or "",
        "details": [
            {
                "text": detail.text,
                **(
                    {"changelog_category": detail.changelog_category.value}
                    if detail.changelog_category is not None
                    else {}
                ),
                "user_visible": detail.user_visible,
            }
            for detail in analysis.details
        ],
        "issue_refs": list(analysis.issue_refs),
    }


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


class _RetryableResponse(Exception):
    pass


__all__ = [
    "OneShotDebug",
    "OneShotResponse",
    "OneShotSource",
    "OneShotSpec",
    "oneshot_pool",
    "decode_cache_payload",
    "encode_cache_payload",
    "fallback_summary",
    "format_types_description",
    "generate_analysis_with_map_reduce",
    "generate_conventional_analysis",
    "generate_fast_commit",
    "generate_summary_from_analysis",
    "summary_from_holistic_analysis",
    "render_prompt",
    "run_oneshot",
    "strip_type_prefix",
]
