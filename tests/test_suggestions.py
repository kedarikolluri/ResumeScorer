"""Offline unit tests for PII redaction, citation verification, and LLM suggestions."""

from __future__ import annotations

import json
import logging
import os

import httpx
import pytest

from resume_matcher.matcher import MatchResult
from resume_matcher.suggestions import (
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
    DEFAULT_GROQ_MODEL,
    DEFAULT_GROQ_TIMEOUT_SECONDS,
    DEFAULT_GROQ_TPM_LIMIT,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_NVIDIA_MAX_TOKENS,
    DEFAULT_NVIDIA_TIMEOUT_SECONDS,
    FakeSuggestionProvider,
    FallbackSuggestionProvider,
    MissingSkillGuidance,
    OpenAICompatibleSuggestionProvider,
    REDACTED_EMAIL,
    REDACTED_LINK,
    REDACTED_PHONE,
    SuggestionConfigError,
    SuggestionItem,
    SuggestionProvider,
    SuggestionProviderError,
    TokenBudgetLimiter,
    _SYSTEM_PROMPT,
    build_default_suggestion_provider,
    build_missing_skill_guidance,
    estimate_tokens,
    filter_grounded_suggestions,
    fit_prompt_to_token_budget,
    generate_grounded_suggestions,
    redact_resume_line,
    redact_resume_lines,
)


def _sample_match_result(
    *,
    matched_skills: list[str] | None = None,
    missing_skills: list[str] | None = None,
) -> MatchResult:
    matched = ["Python", "FastAPI"] if matched_skills is None else matched_skills
    missing = ["Kubernetes", "Terraform"] if missing_skills is None else missing_skills
    return MatchResult(
        matched_skills=matched,
        missing_skills=missing,
        supporting_lines={"Python": ["Built APIs with Python 3.11 and FastAPI."]},
        match_score=50.0,
        skill_score=50.0,
        embedding_score=50.0,
    )


def _json_chat_response(
    content: str,
    *,
    finish_reason: str = "stop",
    extra_message: dict[str, object] | None = None,
    usage: dict[str, int] | None = None,
    status_code: int = 200,
) -> httpx.Response:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if extra_message:
        message.update(extra_message)
    body: dict[str, object] = {
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}]
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(status_code, json=body)


def test_redact_resume_lines_redacts_pii_and_preserves_tech_and_dates() -> None:
    lines = [
        "Alex Example | alex.example@domain.org | +1 (555) 123-4567",
        "Alt phone: +91 98765 43210, UK: +44 20 7946 0958",
        "US formats: (555) 123-4567, 555-123-4567, 555.123.4567, 555 123 4567",
        "Links: https://github.com/alex, www.alex.dev/portfolio.",
        "Profiles: linkedin.com/in/alex-example; github.com/alex-example)",
        "More links: gitlab.com/team/app bitbucket.org/team/repo x.com/alex twitter.com/alex medium.com/@alex",
        "Custom domain path: portfolio.io/projects/demo",
        "Built services with Node.js, React.js, Next.js, Vue.js, Express.js, and Python 3.11.",
        "Files: index.ts and app.py",
        "Senior Engineer 2021-2024 | Engineer 2020 - 2023 | Intern 2019\u20132024",
    ]

    redacted = redact_resume_lines(lines)

    assert redacted[0] == (
        f"Alex Example | {REDACTED_EMAIL} | {REDACTED_PHONE}"
    )
    assert redacted[1] == (
        f"Alt phone: {REDACTED_PHONE}, UK: {REDACTED_PHONE}"
    )
    assert redacted[2] == (
        f"US formats: {REDACTED_PHONE}, {REDACTED_PHONE}, {REDACTED_PHONE}, {REDACTED_PHONE}"
    )
    assert redacted[3] == f"Links: {REDACTED_LINK}, {REDACTED_LINK}."
    assert redacted[4] == f"Profiles: {REDACTED_LINK}; {REDACTED_LINK})"
    assert redacted[5] == (
        f"More links: {REDACTED_LINK} {REDACTED_LINK} {REDACTED_LINK} "
        f"{REDACTED_LINK} {REDACTED_LINK}"
    )
    assert redacted[6] == f"Custom domain path: {REDACTED_LINK}"
    assert redacted[7] == lines[7]
    assert redacted[8] == lines[8]
    assert redacted[9] == lines[9]


def test_redact_resume_line_preserves_trailing_punctuation_on_email_and_url() -> None:
    line = "Contact me@example.com, or visit (https://example.org/work)!"
    assert redact_resume_line(line) == (
        f"Contact {REDACTED_EMAIL}, or visit ({REDACTED_LINK})!"
    )


def test_generate_grounded_suggestions_only_sends_redacted_lines() -> None:
    resume_lines = [
        "Alex Example | alex@secret.example | +1 (555) 234-5678 | https://github.com/alex",
        "Developed Node.js and React.js web apps (2021-2024).",
    ]
    match_result = _sample_match_result()
    provider = FakeSuggestionProvider()
    assert isinstance(provider, SuggestionProvider)

    result = generate_grounded_suggestions(
        resume_lines,
        "Looking for Python, FastAPI, Kubernetes, and Terraform.",
        match_result,
        provider,
    )

    assert provider.call_count == 1
    combined_sent = "\n".join(provider.last_redacted_lines)
    assert "alex@secret.example" not in combined_sent
    assert "+1 (555) 234-5678" not in combined_sent
    assert "https://github.com/alex" not in combined_sent
    assert REDACTED_EMAIL in combined_sent
    assert REDACTED_PHONE in combined_sent
    assert REDACTED_LINK in combined_sent
    assert "Node.js" in combined_sent
    assert "React.js" in combined_sent
    assert "2021-2024" in combined_sent

    assert result.provider == "fake"
    assert len(result.suggestions) == 1
    assert result.suggestions[0].cited_line == provider.last_redacted_lines[0]
    assert result.discarded_count == 0


def test_citation_verification_keeps_exact_redacted_and_discards_invalid() -> None:
    resume_lines = [
        "Reach me at alex@secret.example or github.com/alex",
        "Built FastAPI microservices in Python 3.11 (2020 - 2023).",
    ]
    redacted_first = redact_resume_line(resume_lines[0])
    redacted_second = redact_resume_line(resume_lines[1])

    provider = FakeSuggestionProvider(
        suggestions=[
            SuggestionItem(
                suggestion="Consider keeping contact info concise.",
                cited_line=redacted_first,
            ),
            SuggestionItem(
                suggestion="Quantify request volume if you already tracked it.",
                cited_line=f"  {redacted_second}  ",
            ),
            SuggestionItem(
                suggestion="Hallucinated citation should be dropped.",
                cited_line="Led a Kubernetes migration at Acme Corp.",
            ),
            SuggestionItem(
                suggestion="Slightly altered citation should be dropped.",
                cited_line="Built FastAPI microservices in Python 3.11 (2020-2023).",
            ),
            SuggestionItem(
                suggestion="Empty citation should be dropped.",
                cited_line="   ",
            ),
            SuggestionItem(
                suggestion="   ",
                cited_line=redacted_second,
            ),
        ]
    )

    result = generate_grounded_suggestions(
        resume_lines,
        "Backend role",
        _sample_match_result(),
        provider,
    )

    assert result.suggestions == [
        SuggestionItem(
            suggestion="Consider keeping contact info concise.",
            cited_line=redacted_first,
        ),
        SuggestionItem(
            suggestion="Quantify request volume if you already tracked it.",
            cited_line=redacted_second,
        ),
    ]
    assert result.discarded_count == 4


def test_filter_grounded_suggestions_direct() -> None:
    kept, discarded = filter_grounded_suggestions(
        [
            SuggestionItem("Keep me", "Line A"),
            SuggestionItem("Drop me", "Line B"),
        ],
        ["Line A", ""],
    )
    assert kept == [SuggestionItem("Keep me", "Line A")]
    assert discarded == 1


def test_missing_skill_guidance_format() -> None:
    guidance = build_missing_skill_guidance(["Kubernetes", "Terraform"])
    assert guidance == [
        MissingSkillGuidance(
            skill="Kubernetes",
            message="Kubernetes: add this only if you have used it.",
        ),
        MissingSkillGuidance(
            skill="Terraform",
            message="Terraform: add this only if you have used it.",
        ),
    ]


def test_openai_compatible_provider_valid_json_and_request_shape() -> None:
    captured: dict[str, object] = {}
    resume_lines = [
        "Email: jane@example.com | Phone: 555-987-6543 | https://linkedin.com/in/jane",
        "Maintained Python 3.11 FastAPI backend (2021-2024).",
    ]
    expected_cited = redact_resume_line(resume_lines[1])

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        payload = {
            "suggestions": [
                {
                    "suggestion": "Highlight API responsibilities you already owned.",
                    "cited_line": expected_cited,
                },
                {
                    "suggestion": "Drop hallucinated line.",
                    "cited_line": "Architected multi-region Kubernetes clusters.",
                },
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    provider = OpenAICompatibleSuggestionProvider(
        base_url="https://mock-llm.local/v1/",
        model="test-model-1",
        api_key="test-key-xyz",
        transport=httpx.MockTransport(handler),
    )

    assert provider.is_configured() is True
    assert provider.provider_name == "openai-compatible:test-model-1"

    result = generate_grounded_suggestions(
        resume_lines,
        "Python FastAPI Kubernetes role",
        _sample_match_result(missing_skills=["Kubernetes"]),
        provider,
    )

    assert captured["url"] == "https://mock-llm.local/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key-xyz"

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "test-model-1"
    assert body["temperature"] == 0

    user_message = body["messages"][1]["content"]
    assert "jane@example.com" not in user_message
    assert "555-987-6543" not in user_message
    assert "https://linkedin.com/in/jane" not in user_message
    assert REDACTED_EMAIL in user_message
    assert REDACTED_PHONE in user_message
    assert REDACTED_LINK in user_message

    assert result.provider == "openai-compatible:test-model-1"
    assert result.suggestions == [
        SuggestionItem(
            suggestion="Highlight API responsibilities you already owned.",
            cited_line=expected_cited,
        )
    ]
    assert result.discarded_count == 1
    assert result.missing_skill_guidance == [
        MissingSkillGuidance(
            skill="Kubernetes",
            message="Kubernetes: add this only if you have used it.",
        )
    ]


def test_openai_compatible_provider_parses_fenced_json_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        fenced = (
            "```json\n"
            '{"suggestions": [{"suggestion": "Clarify FastAPI endpoints.", '
            '"cited_line": "Built FastAPI APIs."}]}\n'
            "```"
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": fenced}}]},
        )

    provider = OpenAICompatibleSuggestionProvider(
        base_url="https://mock-llm.local/v1",
        model="fenced-model",
        api_key="sk-test",
        transport=httpx.MockTransport(handler),
    )

    items = provider.propose_suggestions(
        ["Built FastAPI APIs."],
        "FastAPI role",
        _sample_match_result(),
    )
    assert items == [
        SuggestionItem(
            suggestion="Clarify FastAPI endpoints.",
            cited_line="Built FastAPI APIs.",
        )
    ]


def test_openai_compatible_provider_missing_api_key_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://mock-llm.local/v1")
    monkeypatch.setenv("LLM_MODEL", "offline-model")

    provider = OpenAICompatibleSuggestionProvider()
    assert provider.is_configured() is False

    with pytest.raises(SuggestionConfigError):
        provider.propose_suggestions(
            ["Built Python APIs."],
            "Python role",
            _sample_match_result(),
        )


def test_openai_compatible_provider_http_500_raises_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    provider = OpenAICompatibleSuggestionProvider(
        base_url="https://mock-llm.local/v1",
        model="error-model",
        api_key="sk-test",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SuggestionProviderError):
        provider.propose_suggestions(
            ["Built Python APIs."],
            "Python role",
            _sample_match_result(),
        )


@pytest.mark.parametrize(
    "content",
    [
        "not valid json",
        '{"wrong_key": []}',
        '{"suggestions": "not-a-list"}',
        '{"suggestions": [{"suggestion": "Missing cited_line"}]}',
    ],
)
def test_openai_compatible_provider_malformed_json_raises_provider_error(
    content: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    provider = OpenAICompatibleSuggestionProvider(
        base_url="https://mock-llm.local/v1",
        model="bad-json-model",
        api_key="sk-test",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SuggestionProviderError):
        provider.propose_suggestions(
            ["Built Python APIs."],
            "Python role",
            _sample_match_result(),
        )


# ---------------------------------------------------------------------------
# NVIDIA (primary) + Groq (fallback) offline tests
# ---------------------------------------------------------------------------


def test_groq_request_body_exact_shape_and_isolation() -> None:
    captured: dict[str, object] = {}
    line = "Built Python FastAPI APIs."

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _json_chat_response(
            json.dumps(
                {
                    "suggestions": [
                        {
                            "suggestion": "Detail endpoint scope already built.",
                            "cited_line": line,
                        }
                    ]
                }
            )
        )

    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url=DEFAULT_GROQ_BASE_URL,
        model=DEFAULT_GROQ_MODEL,
        api_key="gsk-test-key",
        transport=httpx.MockTransport(handler),
    )

    assert provider.provider_name == "groq:openai/gpt-oss-120b"
    assert provider.timeout == DEFAULT_GROQ_TIMEOUT_SECONDS
    assert provider.timeout == 15.0

    items = provider.propose_suggestions(
        [line],
        "Backend Python role",
        _sample_match_result(),
    )
    assert len(items) == 1
    assert captured["url"] == f"{DEFAULT_GROQ_BASE_URL}/chat/completions"

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["temperature"] == 0
    assert body["max_completion_tokens"] == 1500
    assert body["reasoning_effort"] == "low"
    assert body["include_reasoning"] is False
    assert "reasoning_format" not in body
    assert "chat_template_kwargs" not in body
    assert "max_tokens" not in body
    assert set(body.keys()) == {
        "model",
        "temperature",
        "max_completion_tokens",
        "reasoning_effort",
        "include_reasoning",
        "messages",
    }
    messages = body["messages"]
    assert isinstance(messages, list) and len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == _SYSTEM_PROMPT
    assert messages[1]["role"] == "user"


def test_nvidia_request_body_exact_shape_and_isolation() -> None:
    captured: dict[str, object] = {}
    line = "Built Python FastAPI APIs."

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _json_chat_response(
            json.dumps(
                {
                    "suggestions": [
                        {
                            "suggestion": "Detail endpoint scope already built.",
                            "cited_line": line,
                        }
                    ]
                }
            )
        )

    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url=DEFAULT_LLM_BASE_URL,
        model=DEFAULT_LLM_MODEL,
        api_key="nvapi-test-key",
        transport=httpx.MockTransport(handler),
    )

    assert provider.provider_name == "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b"
    assert provider.timeout == DEFAULT_NVIDIA_TIMEOUT_SECONDS
    assert provider.timeout == 30.0

    items = provider.propose_suggestions(
        [line],
        "Backend Python role",
        _sample_match_result(),
    )
    assert len(items) == 1
    assert captured["url"] == f"{DEFAULT_LLM_BASE_URL}/chat/completions"

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == DEFAULT_LLM_MODEL
    assert body["temperature"] == 0
    assert body["max_tokens"] == DEFAULT_NVIDIA_MAX_TOKENS
    assert body["max_tokens"] == 1024
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body
    assert "include_reasoning" not in body
    assert "reasoning_format" not in body
    assert "max_completion_tokens" not in body
    assert set(body.keys()) == {
        "model",
        "temperature",
        "max_tokens",
        "chat_template_kwargs",
        "messages",
    }


def _valid_groq_handler(cited_line: str, calls: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _json_chat_response(
            json.dumps(
                {
                    "suggestions": [
                        {
                            "suggestion": "Clarify impact using verified work.",
                            "cited_line": cited_line,
                        }
                    ]
                }
            )
        )

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("case_name", "primary_handler", "expected_reason", "expect_auth_error_log"),
    [
        (
            "timeout",
            lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out", request=req)),
            "timeout",
            False,
        ),
        (
            "http_429",
            lambda req: httpx.Response(429, json={"error": {"message": "rate limit"}}),
            "rate_limited",
            False,
        ),
        (
            "http_500",
            lambda req: httpx.Response(500, json={"error": {"message": "server error"}}),
            "server_error",
            False,
        ),
        (
            "http_503",
            lambda req: httpx.Response(503, json={"error": {"message": "unavailable"}}),
            "model_unavailable",
            False,
        ),
        (
            "model_404",
            lambda req: httpx.Response(404, json={"error": {"message": "not found"}}),
            "model_unavailable",
            False,
        ),
        (
            "model_400_not_found",
            lambda req: httpx.Response(
                400,
                json={"error": {"message": "The model does not exist."}},
            ),
            "model_unavailable",
            False,
        ),
        (
            "invalid_key_401",
            lambda req: httpx.Response(401, json={"error": {"message": "unauthorized"}}),
            "invalid_api_key",
            True,
        ),
        (
            "invalid_key_403",
            lambda req: httpx.Response(403, json={"error": {"message": "forbidden"}}),
            "invalid_api_key",
            True,
        ),
        (
            "length_truncated",
            lambda req: _json_chat_response('{"suggestions": [', finish_reason="length"),
            "length_truncated",
            False,
        ),
        (
            "invalid_json_content",
            lambda req: _json_chat_response("not json at all"),
            "unparseable_output",
            False,
        ),
        (
            "non_json_http_body",
            lambda req: httpx.Response(200, text="<html>Bad Gateway</html>"),
            "unparseable_output",
            False,
        ),
        (
            "empty_content",
            lambda req: _json_chat_response("   "),
            "unparseable_output",
            False,
        ),
        (
            "malformed_schema",
            lambda req: _json_chat_response('{"suggestions": "bad"}'),
            "unparseable_output",
            False,
        ),
    ],
)
def test_fallback_triggers_try_each_provider_once(
    case_name: str,
    primary_handler,
    expected_reason: str,
    expect_auth_error_log: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []
    line = "Built Python APIs with FastAPI."

    def wrapped_primary(request: httpx.Request) -> httpx.Response:
        calls.append("nvidia")
        return primary_handler(request)

    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url=DEFAULT_LLM_BASE_URL,
        model=DEFAULT_LLM_MODEL,
        api_key="nvapi-fake-key",
        transport=httpx.MockTransport(wrapped_primary),
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url=DEFAULT_GROQ_BASE_URL,
        model=DEFAULT_GROQ_MODEL,
        api_key="gsk-fake-key",
        transport=_valid_groq_handler(line, calls),
    )
    provider = FallbackSuggestionProvider(primary=primary, fallback=fallback)

    with caplog.at_level(logging.WARNING, logger="resume_matcher.suggestions"):
        result = generate_grounded_suggestions(
            [line],
            "Python role",
            _sample_match_result(),
            provider,
        )

    assert calls == ["nvidia", "groq"], f"Unexpected call sequence for {case_name}"
    assert result.provider == f"groq:{DEFAULT_GROQ_MODEL}"
    assert len(result.suggestions) == 1
    assert result.suggestions[0].cited_line == line

    log_text = caplog.text
    if expect_auth_error_log:
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records, f"Expected ERROR log for {case_name}"
        assert any(
            "authentication failed" in r.getMessage().lower()
            or "invalid or unauthorized api key" in r.getMessage().lower()
            for r in error_records
        )
    else:
        assert expected_reason in log_text or "finish_reason=length" in log_text


def test_finish_reason_length_fails_when_both_providers_truncate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []

    def nvidia_handler(request: httpx.Request) -> httpx.Response:
        calls.append("nvidia")
        return _json_chat_response('{"suggestions": []}', finish_reason="length")

    def groq_handler(request: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _json_chat_response('{"suggestions": []}', finish_reason="length")

    provider = FallbackSuggestionProvider(
        primary=OpenAICompatibleSuggestionProvider(
            provider_kind="nvidia",
            api_key="nvapi-fake",
            transport=httpx.MockTransport(nvidia_handler),
        ),
        fallback=OpenAICompatibleSuggestionProvider(
            provider_kind="groq",
            api_key="gsk-fake",
            transport=httpx.MockTransport(groq_handler),
        ),
    )

    with caplog.at_level(logging.WARNING, logger="resume_matcher.suggestions"):
        with pytest.raises(SuggestionProviderError) as exc_info:
            provider.propose_suggestions(
                ["Built Python APIs."],
                "Python role",
                _sample_match_result(),
            )

    assert calls == ["nvidia", "groq"]
    assert exc_info.value.reason == "length_truncated"
    assert "finish_reason=length" in caplog.text


def test_final_answer_only_ignores_reasoning_fields_and_strips_think_blocks() -> None:
    line = "Developed FastAPI services in Python 3.11."
    valid_json = json.dumps(
        {
            "suggestions": [
                {
                    "suggestion": "Highlight FastAPI service reliability you delivered.",
                    "cited_line": line,
                }
            ]
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        content = f"<think>internal chain of thought</think>\n{valid_json}"
        return _json_chat_response(
            content,
            extra_message={
                "reasoning": '{"suggestions": [{"suggestion": "WRONG", "cited_line": "WRONG"}]}',
                "reasoning_content": '{"suggestions": [{"suggestion": "WRONG2", "cited_line": "WRONG2"}]}',
            },
        )

    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        api_key="nvapi-fake",
        transport=httpx.MockTransport(handler),
    )

    items = provider.propose_suggestions(
        [line],
        "Python role",
        _sample_match_result(),
    )
    assert items == [
        SuggestionItem(
            suggestion="Highlight FastAPI service reliability you delivered.",
            cited_line=line,
        )
    ]

    def unclosed_handler(request: httpx.Request) -> httpx.Response:
        return _json_chat_response("<think>never finished thinking")

    unclosed_provider = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        api_key="gsk-fake",
        transport=httpx.MockTransport(unclosed_handler),
    )
    with pytest.raises(SuggestionProviderError) as exc_info:
        unclosed_provider.propose_suggestions(
            [line],
            "Python role",
            _sample_match_result(),
        )
    assert exc_info.value.reason == "unparseable_output"


def test_shared_pii_redaction_and_citation_check_on_groq_fallback() -> None:
    resume_lines = [
        "Jordan Candidate | jordan@private.example | +1 (555) 777-8888 | https://github.com/jordan",
        "Engineered Python 3.11 FastAPI endpoints (2021-2024).",
    ]
    redacted_second = redact_resume_line(resume_lines[1])
    captured_groq_prompt: dict[str, str] = {}

    def nvidia_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    def groq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_groq_prompt["user"] = body["messages"][1]["content"]
        return _json_chat_response(
            json.dumps(
                {
                    "suggestions": [
                        {
                            "suggestion": "Summarize endpoint ownership already on your resume.",
                            "cited_line": redacted_second,
                        },
                        {
                            "suggestion": "Hallucinated Terraform suggestion.",
                            "cited_line": "Managed Terraform clusters in production.",
                        },
                    ]
                }
            )
        )

    provider = FallbackSuggestionProvider(
        primary=OpenAICompatibleSuggestionProvider(
            provider_kind="nvidia",
            api_key="nvapi-fake",
            transport=httpx.MockTransport(nvidia_handler),
        ),
        fallback=OpenAICompatibleSuggestionProvider(
            provider_kind="groq",
            api_key="gsk-fake",
            transport=httpx.MockTransport(groq_handler),
        ),
    )

    result = generate_grounded_suggestions(
        resume_lines,
        "Python FastAPI Kubernetes Terraform role",
        _sample_match_result(missing_skills=["Kubernetes", "Terraform"]),
        provider,
    )

    sent = captured_groq_prompt["user"]
    assert "jordan@private.example" not in sent
    assert "+1 (555) 777-8888" not in sent
    assert "https://github.com/jordan" not in sent
    assert REDACTED_EMAIL in sent
    assert REDACTED_PHONE in sent
    assert REDACTED_LINK in sent

    assert result.provider == f"groq:{DEFAULT_GROQ_MODEL}"
    assert result.suggestions == [
        SuggestionItem(
            suggestion="Summarize endpoint ownership already on your resume.",
            cited_line=redacted_second,
        )
    ]
    assert result.discarded_count == 1
    assert result.missing_skill_guidance == [
        MissingSkillGuidance(
            skill="Kubernetes",
            message="Kubernetes: add this only if you have used it.",
        ),
        MissingSkillGuidance(
            skill="Terraform",
            message="Terraform: add this only if you have used it.",
        ),
    ]


def test_groq_tpm_budget_trims_whole_lines_and_blocks_over_budget_until_window_expires() -> None:
    resume_lines = [
        f"Experience line {i:03d}: Built reliable Python backend services and REST APIs."
        for i in range(400)
    ]
    long_jd = " ".join(["FastAPI Python PostgreSQL distributed backend engineer"] * 800)
    match_result = _sample_match_result()

    system_tokens = estimate_tokens(_SYSTEM_PROMPT)
    max_input_tokens = DEFAULT_GROQ_TPM_LIMIT - DEFAULT_GROQ_MAX_COMPLETION_TOKENS - system_tokens - 200
    fitted = fit_prompt_to_token_budget(resume_lines, long_jd, match_result, max_input_tokens)
    assert estimate_tokens(fitted) + DEFAULT_GROQ_MAX_COMPLETION_TOKENS <= DEFAULT_GROQ_TPM_LIMIT

    # Every included resume line must be intact and verbatim.
    resume_section = fitted.split(
        "Redacted Resume Lines (cite verbatim from these lines only):\n",
        1,
    )[1]
    included_lines = [ln for ln in resume_section.splitlines() if ln.strip()]
    assert included_lines
    assert included_lines == resume_lines[: len(included_lines)]
    assert len(included_lines) < len(resume_lines)

    # Consecutive calls counting max_completion_tokens=1500 fail locally without hitting Groq.
    fake_now = [100.0]
    limiter = TokenBudgetLimiter(
        max_tokens_per_minute=DEFAULT_GROQ_TPM_LIMIT,
        window_seconds=60.0,
        clock=lambda: fake_now[0],
    )
    http_calls = 0

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return _json_chat_response(
            json.dumps(
                {
                    "suggestions": [
                        {
                            "suggestion": "Keep it factual.",
                            "cited_line": resume_lines[0],
                        }
                    ]
                }
            )
        )

    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        api_key="gsk-fake",
        tpm_limit=DEFAULT_GROQ_TPM_LIMIT,
        max_completion_tokens=DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
        token_budget_limiter=limiter,
        transport=httpx.MockTransport(groq_handler),
    )

    # First call uses fitted prompt (~6200) + system + 1500 <= 8000.
    provider.propose_suggestions(resume_lines, long_jd, match_result)
    assert http_calls == 1

    # Second call immediately exceeds 8000 TPM -> rejected locally without HTTP call.
    with pytest.raises(SuggestionProviderError) as exc_info:
        provider.propose_suggestions(resume_lines, long_jd, match_result)
    assert exc_info.value.reason == "tpm_budget_exceeded"
    assert http_calls == 1

    # Advancing fake clock past 60s expires the rolling window and re-allows requests.
    fake_now[0] += 61.0
    provider.propose_suggestions(resume_lines, long_jd, match_result)
    assert http_calls == 2


def test_zero_secret_and_resume_text_leakage_in_logs_and_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    nvidia_secret = "nvapi-super-secret-999"
    groq_secret = "gsk-super-secret-888"
    resume_marker = "UniqueSecretCandidateLineXYZ"
    jd_marker = "UniqueSecretJobDescriptionXYZ"

    def nvidia_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": f"Invalid key {nvidia_secret} for {resume_marker}"
                }
            },
        )

    def groq_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={
                "error": {
                    "message": f"Server error with {groq_secret} and {jd_marker}"
                }
            },
        )

    provider = FallbackSuggestionProvider(
        primary=OpenAICompatibleSuggestionProvider(
            provider_kind="nvidia",
            api_key=nvidia_secret,
            transport=httpx.MockTransport(nvidia_handler),
        ),
        fallback=OpenAICompatibleSuggestionProvider(
            provider_kind="groq",
            api_key=groq_secret,
            transport=httpx.MockTransport(groq_handler),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger="resume_matcher.suggestions"):
        with pytest.raises(SuggestionProviderError) as exc_info:
            generate_grounded_suggestions(
                [resume_marker],
                jd_marker,
                _sample_match_result(),
                provider,
            )

    combined = caplog.text + "\n" + str(exc_info.value)
    assert nvidia_secret not in combined
    assert groq_secret not in combined
    assert resume_marker not in combined
    assert jd_marker not in combined
    assert "authentication failed" in caplog.text.lower()


def test_build_default_suggestion_provider_and_unconfigured_fallthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)

    provider = build_default_suggestion_provider()
    assert isinstance(provider, FallbackSuggestionProvider)
    assert provider.is_configured() is False
    assert provider.is_fallback_configured() is False
    assert provider.primary_provider_name == f"nvidia:{DEFAULT_LLM_MODEL}"
    assert provider.fallback_provider_name == f"groq:{DEFAULT_GROQ_MODEL}"
    assert provider.provider_name == f"nvidia:{DEFAULT_LLM_MODEL}"

    with pytest.raises(SuggestionConfigError):
        provider.propose_suggestions(
            ["Built Python APIs."],
            "Python role",
            _sample_match_result(),
        )


# ---------------------------------------------------------------------------
# Optional live provider tests (skipped unless corresponding env key is set)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("LLM_API_KEY"),
    reason="LLM_API_KEY not set; skipping live NVIDIA test",
)
def test_live_nvidia_provider_directly() -> None:
    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        model=os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL),
        api_key=os.environ["LLM_API_KEY"],
        timeout=DEFAULT_NVIDIA_TIMEOUT_SECONDS,
        max_tokens=DEFAULT_NVIDIA_MAX_TOKENS,
    )
    sample_resume = [
        "Built REST APIs using Python 3.11 and FastAPI for internal reporting tools.",
        "Maintained PostgreSQL schemas and automated regression tests with pytest.",
    ]
    result = generate_grounded_suggestions(
        sample_resume,
        "Seeking a backend engineer with Python, FastAPI, PostgreSQL, and Kubernetes experience.",
        _sample_match_result(
            matched_skills=["Python", "FastAPI"],
            missing_skills=["Kubernetes"],
        ),
        provider,
    )
    assert result.provider.startswith("nvidia:")
    assert result.missing_skill_guidance == [
        MissingSkillGuidance(
            skill="Kubernetes",
            message="Kubernetes: add this only if you have used it.",
        )
    ]


@pytest.mark.skipif(
    not os.environ.get("LLM_FALLBACK_API_KEY"),
    reason="LLM_FALLBACK_API_KEY not set; skipping live Groq test",
)
def test_live_groq_provider_directly() -> None:
    provider = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url=os.environ.get("LLM_FALLBACK_BASE_URL", DEFAULT_GROQ_BASE_URL),
        model=os.environ.get("LLM_FALLBACK_MODEL", DEFAULT_GROQ_MODEL),
        api_key=os.environ["LLM_FALLBACK_API_KEY"],
        timeout=DEFAULT_GROQ_TIMEOUT_SECONDS,
        max_completion_tokens=DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
        tpm_limit=DEFAULT_GROQ_TPM_LIMIT,
    )
    sample_resume = [
        "Built REST APIs using Python 3.11 and FastAPI for internal reporting tools.",
        "Maintained PostgreSQL schemas and automated regression tests with pytest.",
    ]
    result = generate_grounded_suggestions(
        sample_resume,
        "Seeking a backend engineer with Python, FastAPI, PostgreSQL, and Kubernetes experience.",
        _sample_match_result(
            matched_skills=["Python", "FastAPI"],
            missing_skills=["Kubernetes"],
        ),
        provider,
    )
    assert result.provider.startswith("groq:")
    assert result.missing_skill_guidance == [
        MissingSkillGuidance(
            skill="Kubernetes",
            message="Kubernetes: add this only if you have used it.",
        )
    ]
