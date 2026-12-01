import httpx
import openai
import pytest

from src import cost_tracker, llm_client


def _resp(status: int, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", "https://example.test/v1"))


def rate_limit(msg="Rate limit reached for requests per minute (RPM)", retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    return openai.RateLimitError(msg, response=_resp(429, headers), body=None)


def server_error(status=503):
    return openai.InternalServerError("unavailable", response=_resp(status), body=None)


class _Msg:
    def __init__(self, content):
        self.message = type("M", (), {"content": content})()


class FakeClient:
    """Stands in for openai.OpenAI; `script` is a list of exceptions or response strings."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = type("C", (), {})()
        self.chat.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return type("R", (), {"choices": [_Msg(item)]})()


@pytest.fixture
def clients(monkeypatch):
    fakes: dict[str, FakeClient] = {}
    monkeypatch.setattr(llm_client, "_client", lambda p: fakes[p])
    return fakes


MSG = [{"role": "user", "content": "hi"}]


def test_groq_default_success_and_params(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    clients["groq"] = FakeClient(['{"ok": 1}'])
    out = llm_client.chat(MSG, max_tokens=700, json_mode=True)
    assert (out.text, out.provider, out.fallback) == ('{"ok": 1}', "groq", False)
    call = clients["groq"].calls[0]
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["response_format"] == {"type": "json_object"}
    assert call["max_completion_tokens"] >= 700
    assert call["extra_body"] == {"reasoning_effort": "low"}
    assert cost_tracker.counts() == {"groq-chat": 1}


def test_retries_429_and_5xx_then_succeeds(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    sleeps = []
    monkeypatch.setattr(llm_client, "_sleep", sleeps.append)
    clients["groq"] = FakeClient([rate_limit(retry_after=7), server_error(500), "done"])
    out = llm_client.chat(MSG)
    assert out.text == "done" and out.provider == "groq"
    assert len(clients["groq"].calls) == 3
    assert sleeps[0] == 7.0  # Retry-After honored


def test_falls_back_to_gemini_after_retries(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    clients["groq"] = FakeClient([server_error(503)] * llm_client.MAX_ATTEMPTS)
    clients["gemini"] = FakeClient(["from gemini"])
    out = llm_client.chat(MSG)
    assert (out.provider, out.fallback, out.model) == ("gemini", True, "gemini-3.5-flash-lite")
    assert len(clients["groq"].calls) == llm_client.MAX_ATTEMPTS


def test_daily_quota_not_retried_goes_to_fallback(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    daily = rate_limit("Rate limit reached for model on tokens per day (TPD): Limit 200000")
    assert llm_client.is_daily_quota(daily)
    clients["groq"] = FakeClient([daily])
    clients["gemini"] = FakeClient(["ok"])
    out = llm_client.chat(MSG)
    assert out.provider == "gemini"
    assert len(clients["groq"].calls) == 1


def test_huge_retry_after_not_retried(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    clients["groq"] = FakeClient([rate_limit(retry_after=3600)])
    with pytest.raises(openai.RateLimitError):
        llm_client.chat(MSG)
    assert len(clients["groq"].calls) == 1


def test_bad_request_not_retried_nor_fallback(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    clients["groq"] = FakeClient([openai.BadRequestError("bad param", response=_resp(400), body=None)])
    clients["gemini"] = FakeClient(["unused"])
    with pytest.raises(openai.BadRequestError):
        llm_client.chat(MSG)
    assert clients["gemini"].calls == []


def test_groq_fallback_gemini_forces_gemini(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setenv("GROQ_FALLBACK", "gemini")
    clients["gemini"] = FakeClient(["g"])
    assert llm_client.chat(MSG).provider == "gemini"


def test_fallback_none_and_missing_keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setenv("GROQ_FALLBACK", "none")
    assert llm_client.provider_chain() == ["groq"]
    monkeypatch.delenv("GROQ_FALLBACK")
    monkeypatch.delenv("GROQ_API_KEY")
    assert llm_client.provider_chain() == ["gemini"]  # missing key → provider skipped
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(llm_client.LLMUnavailable):
        llm_client.chat(MSG)


def test_openai_provider_removed(monkeypatch):
    """No paid OpenAI path: METADATA_PROVIDER=openai falls back to the free chain, OPENAI_API_KEY is ignored."""
    monkeypatch.setenv("OPENAI_API_KEY", "z")
    assert "openai" not in llm_client.PROVIDERS
    monkeypatch.setenv("METADATA_PROVIDER", "openai")
    assert llm_client.provider_chain() == []
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert llm_client.provider_chain() == ["groq"]


def test_empty_content_is_retried(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    clients["groq"] = FakeClient(["", "now text"])
    assert llm_client.chat(MSG).text == "now text"


def _status(cls, status, msg="err"):
    return cls(msg, response=_resp(status), body=None)


@pytest.mark.parametrize("exc", [
    _status(openai.AuthenticationError, 401),
    _status(openai.PermissionDeniedError, 403),
    _status(openai.NotFoundError, 404, "model openai/gpt-oss-120b has been decommissioned"),
    openai.APIConnectionError(request=httpx.Request("POST", "https://example.test")),
])
def test_any_api_error_falls_back(monkeypatch, clients, exc):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    clients["groq"] = FakeClient([exc] * llm_client.MAX_ATTEMPTS)
    clients["gemini"] = FakeClient(["ok"])
    out = llm_client.chat(MSG)
    assert out.provider == "gemini" and out.fallback
    assert out.fallback_note().startswith("gemini (groq: ")


def test_free_chain_groq_then_gemini_only(monkeypatch, clients):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(k, "k")
    assert llm_client.provider_chain() == ["groq", "gemini"]
    clients["groq"] = FakeClient([_status(openai.AuthenticationError, 401)])
    clients["gemini"] = FakeClient([rate_limit("quota exceeded: GenerateRequestsPerDayPerProjectPerModel")])
    with pytest.raises(openai.RateLimitError):  # nothing paid to fall back to
        llm_client.chat(MSG)
    monkeypatch.setenv("GROQ_FALLBACK", "gemini")
    assert llm_client.provider_chain() == ["gemini"]
    monkeypatch.setenv("GROQ_FALLBACK", "none")
    assert llm_client.provider_chain() == ["groq"]
    monkeypatch.setenv("METADATA_PROVIDER", "gemini")
    assert llm_client.provider_chain() == ["gemini"]


def test_gemini_model_from_env(monkeypatch, clients):
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-x")
    clients["gemini"] = FakeClient(["ok"])
    assert llm_client.chat(MSG).model == "gemini-x"
    assert clients["gemini"].calls[0]["model"] == "gemini-x"
