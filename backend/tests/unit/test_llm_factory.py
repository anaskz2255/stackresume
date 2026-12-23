"""LLM factory dispatch — provider selection without making network calls."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_unsupported_provider_raises():
    from app.agents.llm_factory import get_llm

    with pytest.raises(ValueError, match="Unsupported provider"):
        get_llm(provider="vapourware", model="ghost")


@pytest.mark.parametrize(
    "provider, expected_cls",
    [
        ("openai", "ChatOpenAI"),
        ("anthropic", "ChatAnthropic"),
        ("google", "ChatGoogleGenerativeAI"),
        ("ollama", "ChatOllama"),
    ],
)
def test_provider_dispatch(provider, expected_cls, monkeypatch):
    """Verify each provider branch instantiates the matching LangChain class.

    No actual network handshake happens — LangChain's constructors validate
    args lazily on first invoke.
    """
    from app.config import settings
    monkeypatch.setattr(settings, "openai_api_key", "sk-fake", raising=False)
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-fake", raising=False)
    monkeypatch.setattr(settings, "google_api_key", "fake", raising=False)

    from app.agents.llm_factory import get_llm

    llm = get_llm(provider=provider, model=None)
    assert type(llm).__name__ == expected_cls


def test_defaults_to_settings(monkeypatch):
    from app.config import settings
    from app.agents.llm_factory import get_llm

    monkeypatch.setattr(settings, "llm_provider", "google", raising=False)
    monkeypatch.setattr(settings, "llm_model", "gemini-2.5-flash", raising=False)
    monkeypatch.setattr(settings, "google_api_key", "fake", raising=False)

    llm = get_llm()
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"


def test_custom_provider_uses_openai_compatible(monkeypatch):
    """LLM_PROVIDER=custom routes through ChatOpenAI with OPENAI_BASE_URL."""
    import os
    from app.config import settings
    from app.agents.llm_factory import get_llm

    monkeypatch.setattr(settings, "openai_api_key", "sk-fake", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://custom.example/v1")

    llm = get_llm(provider="custom", model="my-model")
    # Custom uses ChatOpenAI under the hood.
    assert type(llm).__name__ == "ChatOpenAI"


@pytest.mark.parametrize("responses", [False, True])
def test_custom_provider_request_format_and_headers(monkeypatch, responses):
    """Exercise the SDK request locally, without sending a provider request."""
    import json
    import httpx
    from langchain_core.messages import HumanMessage
    from app.agents.graph import _content_to_text
    from app.agents.llm_factory import get_llm
    from app.config import settings

    requests = []

    def fake_send(client, request, **kwargs):
        requests.append(request)
        if responses:
            body = {
                "id": "resp_test", "object": "response", "created_at": 1,
                "model": "test-model", "status": "completed",
                "output": [{"id": "msg_test", "type": "message", "role": "assistant",
                            "status": "completed", "content": [{"type": "output_text",
                            "text": "hello", "annotations": []}]}],
            }
        else:
            body = {
                "id": "chat_test", "object": "chat.completion", "created": 1,
                "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hello"}}],
            }
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    monkeypatch.setattr(settings, "openai_api_key", "sk-fake")
    monkeypatch.setattr(settings, "openai_base_url", "https://provider.example/v1")
    monkeypatch.setattr(settings, "openai_use_responses_api", responses)
    monkeypatch.setattr(settings, "openai_custom_headers", {"x-example": "value"})

    reply = get_llm(provider="custom", model="test-model").invoke([HumanMessage(content="ping")])
    assert _content_to_text(reply.content) == "hello"
    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == ("/v1/responses" if responses else "/v1/chat/completions")
    assert request.headers["authorization"] == "Bearer sk-fake"
    assert request.headers["x-example"] == "value"
    payload = json.loads(request.content)
    assert payload["model"] == "test-model"
    assert ("input" if responses else "messages") in payload
