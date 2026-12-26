"""Optional, PII-redacted, citation-verified LLM resume suggestions."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from resume_matcher.matcher import MatchResult

logger = logging.getLogger(__name__)

DEFAULT_LLM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_LLM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_NVIDIA_TIMEOUT_SECONDS = 30.0
DEFAULT_NVIDIA_MAX_TOKENS = 1024

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_TIMEOUT_SECONDS = 15.0
DEFAULT_GROQ_MAX_COMPLETION_TOKENS = 1500
DEFAULT_GROQ_TPM_LIMIT = 8000

UNAVAILABLE_SUGGESTIONS_NOTICE = (
    "AI suggestions are temporarily unavailable; showing your match results above."
)

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_LINK = "[REDACTED_LINK]"
REDACTED_PHONE = "[REDACTED_PHONE]"

_SYSTEM_PROMPT = (
    "You are a resume review assistant. "
    "Base every suggestion ONLY on the provided redacted resume lines. "
    "NEVER invent skills, projects, tools, metrics, or experience. "
    'For any missing skill, only note: "add this only if you have used it." '
    "Return ONLY valid JSON with this exact shape: "
    '{"suggestions": [{"suggestion": "...", "cited_line": "<exact verbatim resume line>"}]}. '
    "Every cited_line must be copied verbatim from the provided resume lines."
)

_TRAILING_PUNCTUATION = ".,;:!?]}>\"'"

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9._%+-])"
)

_SCHEME_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)

_DOMAIN_LINK_RE = re.compile(
    r"(?<![A-Za-z0-9@./-])"
    r"(?:"
    r"(?:[A-Za-z0-9-]+\.)*"
    r"(?:linkedin\.com|github\.com|gitlab\.com|bitbucket\.org|x\.com|twitter\.com|medium\.com)"
    r"(?:/[^\s]*)?"
    r"|"
    r"(?:[A-Za-z0-9-]+\.)+"
    r"(?:com|org|net|io|dev|co|ai|me|edu|gov|app|info|xyz)"
    r"/[^\s]*"
    r")",
    re.IGNORECASE,
)

_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9+])"
    r"(?:"
    r"\+\d{7,15}"
    r"|"
    r"(?:(?:\+\d{1,3}|\(\+\d{1,3}\))[\s.-]*)?"
    r"(?:\(\d{1,4}\)[\s.-]*|\d{1,4}[\s.-])?"
    r"\d{1,5}(?:[\s.-]+\d{2,5}){1,4}"
    r")"
    r"(?![A-Za-z0-9])"
)

_YEAR_RANGE_RE = re.compile(r"^(\d{4})\s*[-–—]\s*(\d{4})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)

_MODEL_UNAVAILABLE_KEYWORDS = (
    "model",
    "not found",
    "decommissioned",
    "unavailable",
    "does not exist",
)

ProviderKind = Literal["nvidia", "groq", "generic"]


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _split_trailing_punctuation(text: str) -> tuple[str, str]:
    """Detach trailing sentence/wrapper punctuation from a matched link."""
    end = len(text)
    while end > 0:
        char = text[end - 1]
        if char in _TRAILING_PUNCTUATION:
            end -= 1
        elif char == ")" and text[:end].count("(") < text[:end].count(")"):
            end -= 1
        else:
            break
    return text[:end], text[end:]


def _replace_link(match: re.Match[str]) -> str:
    _, trailing = _split_trailing_punctuation(match.group(0))
    return f"{REDACTED_LINK}{trailing}"


def _replace_phone(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = sum(ch.isdigit() for ch in raw)
    if digits < 7 or digits > 15:
        return raw

    year_match = _YEAR_RANGE_RE.fullmatch(raw)
    if year_match:
        start_year, end_year = int(year_match.group(1)), int(year_match.group(2))
        if 1900 <= start_year <= 2100 and 1900 <= end_year <= 2100:
            return raw

    iso_match = _ISO_DATE_RE.fullmatch(raw)
    if iso_match:
        month, day = int(iso_match.group(2)), int(iso_match.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return raw

    return REDACTED_PHONE


def redact_resume_line(line: str) -> str:
    """Redact emails, URLs/profile links, and phone numbers from a resume line."""
    redacted = _EMAIL_RE.sub(REDACTED_EMAIL, line)
    redacted = _SCHEME_URL_RE.sub(_replace_link, redacted)
    redacted = _DOMAIN_LINK_RE.sub(_replace_link, redacted)
    redacted = _PHONE_RE.sub(_replace_phone, redacted)
    return redacted


def redact_resume_lines(lines: list[str]) -> list[str]:
    """Redact PII and links from every line before sending text to an LLM."""
    return [redact_resume_line(line) for line in lines]


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count for prompt/budget enforcement."""
    if not text:
        return 0
    return max(1, max(math.ceil(len(text) / 3.5), math.ceil(len(text.split()) * 1.35)))


def _trim_text_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim text cleanly so ``estimate_tokens(result) <= max_tokens``."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    lo = 0
    hi = len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip()
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    # Prefer ending on a whitespace boundary when doing so keeps most of the slice.
    if best and len(best) < len(text) and not text[len(best)].isspace():
        last_space = best.rfind(" ")
        if last_space > len(best) // 2:
            best = best[:last_space].rstrip()

    return best


class TokenBudgetLimiter:
    """Thread-safe rolling-window token-per-minute budget limiter."""

    def __init__(
        self,
        max_tokens_per_minute: int = DEFAULT_GROQ_TPM_LIMIT,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_tokens_per_minute = max(1, int(max_tokens_per_minute))
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: list[tuple[float, int]] = []

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self._entries = [(ts, count) for ts, count in self._entries if ts > cutoff]

    def reserve(self, estimated_tokens: int) -> tuple[bool, int]:
        """Reserve ``estimated_tokens`` in the current rolling window if it fits."""
        tokens = max(0, int(estimated_tokens))
        with self._lock:
            now = self._clock()
            self._prune(now)
            used = sum(count for _, count in self._entries)
            if used + tokens > self.max_tokens_per_minute:
                return False, used
            self._entries.append((now, tokens))
            return True, used + tokens

    def reconcile(self, reserved_tokens: int, actual_tokens: int) -> None:
        """Update the latest matching reservation to actual provider-reported usage."""
        if actual_tokens <= 0:
            return
        reserved = max(0, int(reserved_tokens))
        actual = int(actual_tokens)
        with self._lock:
            now = self._clock()
            self._prune(now)
            for idx in range(len(self._entries) - 1, -1, -1):
                ts, count = self._entries[idx]
                if count == reserved:
                    self._entries[idx] = (ts, actual)
                    return


@dataclass(frozen=True)
class SuggestionItem:
    """A single improvement suggestion anchored to a verbatim redacted resume line."""

    suggestion: str
    cited_line: str


@dataclass(frozen=True)
class MissingSkillGuidance:
    """Non-fabricated guidance for a skill absent from the resume."""

    skill: str
    message: str


@dataclass(frozen=True)
class SuggestionsResult:
    """Verified suggestions plus deterministic guidance for missing skills."""

    provider: str
    suggestions: list[SuggestionItem]
    missing_skill_guidance: list[MissingSkillGuidance]
    discarded_count: int = 0


class SuggestionProviderError(RuntimeError):
    """Raised when a suggestion provider fails or returns malformed output."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "provider_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


class SuggestionConfigError(SuggestionProviderError):
    """Raised when a suggestion provider is missing required configuration."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "not_configured",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, reason=reason, status_code=status_code)


def build_missing_skill_guidance(
    missing_skills: Sequence[str],
) -> list[MissingSkillGuidance]:
    """Build honest, non-inventive guidance for every missing job-description skill."""
    return [
        MissingSkillGuidance(
            skill=skill,
            message=f"{skill}: add this only if you have used it.",
        )
        for skill in missing_skills
    ]


def filter_grounded_suggestions(
    raw_items: Sequence[SuggestionItem],
    allowed_lines: Sequence[str],
) -> tuple[list[SuggestionItem], int]:
    """Keep only non-empty suggestions whose citation exactly matches an allowed line."""
    allowed = {line.strip() for line in allowed_lines if line.strip()}
    kept: list[SuggestionItem] = []
    discarded = 0

    for item in raw_items:
        suggestion = item.suggestion.strip()
        cited_line = item.cited_line.strip()
        if suggestion and cited_line in allowed:
            kept.append(SuggestionItem(suggestion=suggestion, cited_line=cited_line))
        else:
            discarded += 1

    return kept, discarded


@runtime_checkable
class SuggestionProvider(Protocol):
    """Protocol implemented by optional resume-suggestion backends."""

    provider_name: str

    def propose_suggestions(
        self,
        redacted_resume_lines: list[str],
        job_description: str,
        match_result: MatchResult,
    ) -> list[SuggestionItem]: ...


def generate_grounded_suggestions(
    resume_lines: list[str],
    job_description: str,
    match_result: MatchResult,
    provider: SuggestionProvider,
) -> SuggestionsResult:
    """Redact resume lines, call the provider, and verify every returned citation."""
    redacted_lines = redact_resume_lines(resume_lines)
    propose_with_provider = getattr(provider, "propose_suggestions_with_provider", None)
    if callable(propose_with_provider):
        raw_items, used_provider_name = propose_with_provider(
            redacted_lines,
            job_description,
            match_result,
        )
    else:
        raw_items = provider.propose_suggestions(
            redacted_lines,
            job_description,
            match_result,
        )
        used_provider_name = provider.provider_name

    verified, discarded = filter_grounded_suggestions(raw_items, redacted_lines)
    guidance = build_missing_skill_guidance(match_result.missing_skills)

    return SuggestionsResult(
        provider=used_provider_name,
        suggestions=verified,
        missing_skill_guidance=guidance,
        discarded_count=discarded,
    )


def _build_user_prompt(
    redacted_resume_lines: list[str],
    job_description: str,
    match_result: MatchResult,
) -> str:
    resume_block = "\n".join(redacted_resume_lines)
    matched = ", ".join(match_result.matched_skills) or "None"
    missing = ", ".join(match_result.missing_skills) or "None"
    return (
        "Job Description:\n"
        f"{job_description}\n\n"
        f"Matched skills: {matched}\n"
        f"Missing skills: {missing}\n\n"
        "Redacted Resume Lines (cite verbatim from these lines only):\n"
        f"{resume_block}"
    )


def fit_prompt_to_token_budget(
    redacted_resume_lines: list[str],
    job_description: str,
    match_result: MatchResult,
    max_input_tokens: int,
) -> str:
    """Fit prompt inside ``max_input_tokens`` without altering any kept resume line."""
    prompt = _build_user_prompt(redacted_resume_lines, job_description, match_result)
    if estimate_tokens(prompt) <= max_input_tokens:
        return prompt

    max_jd_tokens = max(0, max_input_tokens // 2)
    trimmed_jd = (
        _trim_text_to_token_budget(job_description, max_jd_tokens)
        if estimate_tokens(job_description) > max_jd_tokens
        else job_description
    )

    kept_lines: list[str] = []
    for line in redacted_resume_lines:
        candidate_prompt = _build_user_prompt(
            [*kept_lines, line],
            trimmed_jd,
            match_result,
        )
        if estimate_tokens(candidate_prompt) <= max_input_tokens:
            kept_lines.append(line)
        else:
            break

    return _build_user_prompt(kept_lines, trimmed_jd, match_result)


def _strip_code_fence(text: str) -> str:
    """Remove a surrounding markdown code fence if present."""
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _strip_thinking_blocks(content: str) -> str:
    """Remove ``<think>...</think>`` and any unclosed ``<think>...`` tail."""
    without_closed = _THINK_BLOCK_RE.sub("", content)
    return _UNCLOSED_THINK_RE.sub("", without_closed).strip()


def _parse_suggestions_content(content: str) -> list[SuggestionItem]:
    """Parse JSON model output into ``SuggestionItem`` records."""
    cleaned = _strip_code_fence(content)
    try:
        payload: Any = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SuggestionProviderError(
            "Suggestion provider returned invalid JSON.",
            reason="unparseable_output",
        ) from exc

    if not isinstance(payload, dict) or not isinstance(
        payload.get("suggestions"), list
    ):
        raise SuggestionProviderError(
            "Suggestion provider JSON must be an object containing a 'suggestions' list.",
            reason="unparseable_output",
        )

    items: list[SuggestionItem] = []
    for index, entry in enumerate(payload["suggestions"]):
        if not isinstance(entry, dict):
            raise SuggestionProviderError(
                f"Suggestion entry at index {index} must be an object.",
                reason="unparseable_output",
            )
        suggestion = entry.get("suggestion")
        cited_line = entry.get("cited_line")
        if not isinstance(suggestion, str) or not isinstance(cited_line, str):
            raise SuggestionProviderError(
                f"Suggestion entry at index {index} must have string 'suggestion' and 'cited_line'.",
                reason="unparseable_output",
            )
        items.append(SuggestionItem(suggestion=suggestion, cited_line=cited_line))

    return items


def _error_mentions_model_unavailable(response: httpx.Response) -> bool:
    """Inspect a parsed JSON error payload safely for model-unavailable indicators."""
    try:
        payload: Any = response.json()
    except ValueError:
        return False

    if not isinstance(payload, dict):
        return False

    parts: list[str] = []
    error_obj = payload.get("error")
    if isinstance(error_obj, dict):
        for key in ("message", "code", "type"):
            value = error_obj.get(key)
            if isinstance(value, str):
                parts.append(value.lower())
    elif isinstance(error_obj, str):
        parts.append(error_obj.lower())
    else:
        for key in ("message", "detail", "code"):
            value = payload.get(key)
            if isinstance(value, str):
                parts.append(value.lower())

    combined = " ".join(parts)
    if not combined:
        return False
    return any(keyword in combined for keyword in _MODEL_UNAVAILABLE_KEYWORDS)


class OpenAICompatibleSuggestionProvider:
    """Suggestion provider targeting an OpenAI-compatible ``/chat/completions`` API."""

    def __init__(
        self,
        *,
        provider_kind: ProviderKind = "generic",
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        tpm_limit: int | None = None,
        token_budget_limiter: TokenBudgetLimiter | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider_kind: ProviderKind = provider_kind
        if provider_kind == "groq":
            self.base_url = (
                os.getenv("LLM_FALLBACK_BASE_URL", DEFAULT_GROQ_BASE_URL)
                if base_url is None
                else base_url
            ).strip()
            self.model = (
                os.getenv("LLM_FALLBACK_MODEL", DEFAULT_GROQ_MODEL)
                if model is None
                else model
            ).strip()
            self.api_key = (
                os.getenv("LLM_FALLBACK_API_KEY", "") if api_key is None else api_key
            ).strip()
            self.timeout = (
                DEFAULT_GROQ_TIMEOUT_SECONDS if timeout is None else float(timeout)
            )
            self.max_tokens = max_tokens
            self.max_completion_tokens: int | None = (
                DEFAULT_GROQ_MAX_COMPLETION_TOKENS
                if max_completion_tokens is None
                else int(max_completion_tokens)
            )
            self.tpm_limit: int | None = (
                DEFAULT_GROQ_TPM_LIMIT if tpm_limit is None else int(tpm_limit)
            )
            self.token_budget_limiter: TokenBudgetLimiter | None = (
                TokenBudgetLimiter(max_tokens_per_minute=self.tpm_limit)
                if token_budget_limiter is None
                else token_budget_limiter
            )
        else:
            self.base_url = (
                os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
                if base_url is None
                else base_url
            ).strip()
            self.model = (
                os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL) if model is None else model
            ).strip()
            self.api_key = (
                os.getenv("LLM_API_KEY", "") if api_key is None else api_key
            ).strip()
            self.timeout = (
                DEFAULT_NVIDIA_TIMEOUT_SECONDS if timeout is None else float(timeout)
            )
            self.max_tokens = (
                DEFAULT_NVIDIA_MAX_TOKENS
                if (max_tokens is None and provider_kind == "nvidia")
                else max_tokens
            )
            self.max_completion_tokens = max_completion_tokens
            self.tpm_limit = tpm_limit
            self.token_budget_limiter = token_budget_limiter

        self._client = client
        self._transport = transport

    @property
    def _provider_label(self) -> str:
        if self.provider_kind == "nvidia":
            return "nvidia"
        if self.provider_kind == "groq":
            return "groq"
        return "openai-compatible"

    @property
    def provider_name(self) -> str:
        """Identifier for this provider and configured model."""
        return f"{self._provider_label}:{self.model}"

    def is_configured(self) -> bool:
        """Return whether base URL, model, and API key are all populated."""
        return bool(self.api_key and self.base_url and self.model)

    def _build_request_body(self, user_prompt: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        if self.provider_kind == "nvidia":
            return {
                "model": self.model,
                "temperature": 0,
                "max_tokens": (
                    self.max_tokens
                    if self.max_tokens is not None
                    else DEFAULT_NVIDIA_MAX_TOKENS
                ),
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": messages,
            }
        if self.provider_kind == "groq":
            return {
                "model": self.model,
                "temperature": 0,
                "max_completion_tokens": (
                    self.max_completion_tokens
                    if self.max_completion_tokens is not None
                    else DEFAULT_GROQ_MAX_COMPLETION_TOKENS
                ),
                "reasoning_effort": "low",
                "include_reasoning": False,
                "messages": messages,
            }
        return {
            "model": self.model,
            "temperature": 0,
            "messages": messages,
        }

    def _classify_http_status_error(
        self, response: httpx.Response
    ) -> SuggestionProviderError:
        status_code = response.status_code
        if status_code in (401, 403):
            logger.error(
                "LLM provider '%s' (model=%s) authentication failed (HTTP %d): "
                "invalid or unauthorized API key.",
                self._provider_label,
                self.model,
                status_code,
            )
            return SuggestionProviderError(
                f"LLM provider '{self._provider_label}' authentication failed (HTTP {status_code}).",
                reason="invalid_api_key",
                status_code=status_code,
            )

        if status_code == 429:
            reason = "rate_limited"
        elif status_code in (404, 410):
            reason = "model_unavailable"
        elif status_code == 400:
            reason = (
                "model_unavailable"
                if _error_mentions_model_unavailable(response)
                else "http_error"
            )
        elif 500 <= status_code <= 599:
            reason = (
                "model_unavailable"
                if _error_mentions_model_unavailable(response)
                else "server_error"
            )
        else:
            reason = "http_error"

        logger.warning(
            "LLM provider '%s' (model=%s) request failed (HTTP %d, reason=%s).",
            self._provider_label,
            self.model,
            status_code,
            reason,
        )
        return SuggestionProviderError(
            f"LLM provider '{self._provider_label}' request failed (HTTP {status_code}, reason={reason}).",
            reason=reason,
            status_code=status_code,
        )

    def propose_suggestions(
        self,
        redacted_resume_lines: list[str],
        job_description: str,
        match_result: MatchResult,
    ) -> list[SuggestionItem]:
        """Request grounded JSON suggestions from the configured chat-completions endpoint."""
        if not self.is_configured():
            raise SuggestionConfigError(
                f"LLM provider '{self._provider_label}' is not configured.",
                reason="not_configured",
            )

        reserved_tokens = 0
        if self.provider_kind == "groq":
            tpm_limit = self.tpm_limit or DEFAULT_GROQ_TPM_LIMIT
            max_completion = (
                self.max_completion_tokens
                if self.max_completion_tokens is not None
                else DEFAULT_GROQ_MAX_COMPLETION_TOKENS
            )
            system_tokens = estimate_tokens(_SYSTEM_PROMPT)
            max_input_tokens = max(256, tpm_limit - max_completion - system_tokens - 200)
            user_prompt = fit_prompt_to_token_budget(
                redacted_resume_lines,
                job_description,
                match_result,
                max_input_tokens,
            )
            estimated_total = (
                system_tokens + estimate_tokens(user_prompt) + max_completion
            )
            if self.token_budget_limiter is not None:
                allowed, used = self.token_budget_limiter.reserve(estimated_total)
                if not allowed:
                    logger.warning(
                        "LLM provider '%s' (model=%s) skipped request "
                        "(reason=tpm_budget_exceeded, used=%d, requested=%d, limit=%d).",
                        self._provider_label,
                        self.model,
                        used,
                        estimated_total,
                        tpm_limit,
                    )
                    raise SuggestionProviderError(
                        f"LLM provider '{self._provider_label}' skipped request "
                        "(reason=tpm_budget_exceeded).",
                        reason="tpm_budget_exceeded",
                    )
                reserved_tokens = estimated_total
        else:
            user_prompt = _build_user_prompt(
                redacted_resume_lines,
                job_description,
                match_result,
            )

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = self._build_request_body(user_prompt)

        try:
            if self._client is not None:
                response = self._client.post(url, headers=headers, json=body)
            else:
                with httpx.Client(
                    timeout=self.timeout,
                    transport=self._transport,
                ) as client:
                    response = client.post(url, headers=headers, json=body)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            logger.warning(
                "LLM provider '%s' (model=%s) request timed out (reason=timeout).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' request timed out.",
                reason="timeout",
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise self._classify_http_status_error(exc.response) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "LLM provider '%s' (model=%s) network error (reason=network_error).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' network request failed.",
                reason="network_error",
            ) from exc

        try:
            response_data: Any = response.json()
        except ValueError as exc:
            logger.warning(
                "LLM provider '%s' (model=%s) returned non-JSON HTTP body "
                "(HTTP %d, reason=unparseable_output).",
                self._provider_label,
                self.model,
                response.status_code,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' returned non-JSON HTTP body.",
                reason="unparseable_output",
                status_code=response.status_code,
            ) from exc

        if isinstance(response_data, dict):
            usage = response_data.get("usage")
            if (
                self.token_budget_limiter is not None
                and reserved_tokens > 0
                and isinstance(usage, dict)
            ):
                total_tokens = usage.get("total_tokens")
                if (
                    isinstance(total_tokens, int)
                    and not isinstance(total_tokens, bool)
                    and total_tokens > 0
                ):
                    self.token_budget_limiter.reconcile(reserved_tokens, total_tokens)

        try:
            choice = response_data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning(
                "LLM provider '%s' (model=%s) response missing choices[0] "
                "(reason=unparseable_output).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' response is missing choices[0].",
                reason="unparseable_output",
                status_code=response.status_code,
            ) from exc

        if not isinstance(choice, dict):
            logger.warning(
                "LLM provider '%s' (model=%s) returned non-object choice "
                "(reason=unparseable_output).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' response choice must be an object.",
                reason="unparseable_output",
                status_code=response.status_code,
            )

        if choice.get("finish_reason") == "length":
            logger.warning(
                "LLM provider '%s' (model=%s) truncated response (finish_reason=length).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' truncated response (finish_reason=length).",
                reason="length_truncated",
                status_code=response.status_code,
            )

        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            logger.warning(
                "LLM provider '%s' (model=%s) response missing string message.content "
                "(reason=unparseable_output).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' message content must be a string.",
                reason="unparseable_output",
                status_code=response.status_code,
            )

        cleaned_content = _strip_thinking_blocks(content)
        if not cleaned_content:
            logger.warning(
                "LLM provider '%s' (model=%s) returned empty content "
                "(reason=unparseable_output).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                f"LLM provider '{self._provider_label}' returned empty content.",
                reason="unparseable_output",
                status_code=response.status_code,
            )

        try:
            return _parse_suggestions_content(cleaned_content)
        except SuggestionProviderError as exc:
            logger.warning(
                "LLM provider '%s' (model=%s) returned unparseable suggestion output "
                "(reason=unparseable_output).",
                self._provider_label,
                self.model,
            )
            raise SuggestionProviderError(
                str(exc),
                reason="unparseable_output",
                status_code=response.status_code,
            ) from exc


class FallbackSuggestionProvider:
    """Tries a primary provider once and falls back once on provider failure."""

    def __init__(
        self,
        primary: SuggestionProvider,
        fallback: SuggestionProvider | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback

    @staticmethod
    def _provider_configured(provider: SuggestionProvider | None) -> bool:
        if provider is None:
            return False
        checker = getattr(provider, "is_configured", None)
        if callable(checker):
            return bool(checker())
        return True

    def is_configured(self) -> bool:
        """Return whether the primary or fallback provider is configured."""
        return self._provider_configured(self.primary) or self._provider_configured(
            self.fallback
        )

    def is_fallback_configured(self) -> bool:
        """Return whether the fallback provider is configured."""
        return self._provider_configured(self.fallback)

    @property
    def primary_provider_name(self) -> str:
        """Identifier for the primary provider."""
        return self.primary.provider_name

    @property
    def fallback_provider_name(self) -> str | None:
        """Identifier for the fallback provider, if present."""
        return self.fallback.provider_name if self.fallback is not None else None

    @property
    def provider_name(self) -> str:
        """Identifier for the active default provider."""
        if self._provider_configured(self.primary):
            return self.primary.provider_name
        if self._provider_configured(self.fallback) and self.fallback is not None:
            return self.fallback.provider_name
        return self.primary.provider_name

    def propose_suggestions_with_provider(
        self,
        redacted_resume_lines: list[str],
        job_description: str,
        match_result: MatchResult,
    ) -> tuple[list[SuggestionItem], str]:
        """Try primary once, falling back once on ``SuggestionProviderError``."""
        primary_configured = self._provider_configured(self.primary)
        fallback_configured = self._provider_configured(self.fallback)

        if not primary_configured and not fallback_configured:
            raise SuggestionConfigError(
                "No LLM suggestion provider is configured: set LLM_API_KEY or LLM_FALLBACK_API_KEY.",
                reason="not_configured",
            )

        primary_error: SuggestionProviderError | None = None
        if primary_configured:
            try:
                items = self.primary.propose_suggestions(
                    redacted_resume_lines,
                    job_description,
                    match_result,
                )
                return items, self.primary.provider_name
            except SuggestionProviderError as exc:
                primary_error = exc
                if exc.reason == "invalid_api_key":
                    logger.error(
                        "LLM primary provider '%s' failed due to invalid or unauthorized API key "
                        "(status=%s).",
                        self.primary.provider_name,
                        exc.status_code,
                    )
                else:
                    logger.warning(
                        "LLM primary provider '%s' failed (reason=%s, status=%s).",
                        self.primary.provider_name,
                        exc.reason,
                        exc.status_code,
                    )
        else:
            logger.warning(
                "LLM primary provider '%s' is not configured; trying fallback.",
                self.primary.provider_name,
            )

        if fallback_configured and self.fallback is not None:
            try:
                items = self.fallback.propose_suggestions(
                    redacted_resume_lines,
                    job_description,
                    match_result,
                )
                return items, self.fallback.provider_name
            except SuggestionProviderError as fallback_exc:
                logger.warning(
                    "LLM fallback provider '%s' failed (reason=%s, status=%s).",
                    self.fallback.provider_name,
                    fallback_exc.reason,
                    fallback_exc.status_code,
                )
                if primary_error is not None:
                    raise SuggestionProviderError(
                        "Both primary and fallback LLM suggestion providers failed.",
                        reason=primary_error.reason,
                    ) from fallback_exc
                raise

        assert primary_error is not None
        raise primary_error

    def propose_suggestions(
        self,
        redacted_resume_lines: list[str],
        job_description: str,
        match_result: MatchResult,
    ) -> list[SuggestionItem]:
        """Delegate to ``propose_suggestions_with_provider`` and return only items."""
        items, _ = self.propose_suggestions_with_provider(
            redacted_resume_lines,
            job_description,
            match_result,
        )
        return items


def build_default_suggestion_provider() -> FallbackSuggestionProvider:
    """Build the default NVIDIA (primary) + Groq (fallback) suggestion provider."""
    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        api_key=os.getenv("LLM_API_KEY", ""),
        timeout=_parse_float_env(
            "LLM_TIMEOUT_SECONDS",
            DEFAULT_NVIDIA_TIMEOUT_SECONDS,
        ),
        max_tokens=DEFAULT_NVIDIA_MAX_TOKENS,
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url=os.getenv("LLM_FALLBACK_BASE_URL", DEFAULT_GROQ_BASE_URL),
        model=os.getenv("LLM_FALLBACK_MODEL", DEFAULT_GROQ_MODEL),
        api_key=os.getenv("LLM_FALLBACK_API_KEY", ""),
        timeout=_parse_float_env(
            "LLM_FALLBACK_TIMEOUT_SECONDS",
            DEFAULT_GROQ_TIMEOUT_SECONDS,
        ),
        max_completion_tokens=DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
        tpm_limit=_parse_int_env("LLM_FALLBACK_TPM_LIMIT", DEFAULT_GROQ_TPM_LIMIT),
    )
    return FallbackSuggestionProvider(primary=primary, fallback=fallback)


class FakeSuggestionProvider:
    """Deterministic offline provider that records inputs for unit tests."""

    def __init__(
        self,
        suggestions: Sequence[SuggestionItem] | None = None,
        *,
        provider_name: str = "fake",
    ) -> None:
        self.provider_name = provider_name
        self._suggestions = list(suggestions) if suggestions is not None else None
        self.last_redacted_lines: list[str] = []
        self.last_job_description: str = ""
        self.last_match_result: MatchResult | None = None
        self.call_count: int = 0

    def propose_suggestions(
        self,
        redacted_resume_lines: list[str],
        job_description: str,
        match_result: MatchResult,
    ) -> list[SuggestionItem]:
        """Record received inputs and return configured or default fake suggestions."""
        self.call_count += 1
        self.last_redacted_lines = list(redacted_resume_lines)
        self.last_job_description = job_description
        self.last_match_result = match_result

        if self._suggestions is not None:
            return list(self._suggestions)
        if redacted_resume_lines:
            return [
                SuggestionItem(
                    suggestion="Clarify the scope of this work using facts already on your resume.",
                    cited_line=redacted_resume_lines[0],
                )
            ]
        return []
