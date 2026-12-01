"""Text LLM calls (prompt expansion + metadata) over OpenAI-compatible endpoints.

Provider selection (env):
  METADATA_PROVIDER = groq (default) | openai      — openai = rollback to gpt-4o-mini (paid)
  GROQ_FALLBACK     = auto (default) | gemini | none
      auto   : Groq → Gemini → OpenAI gpt-4o-mini (paid, last resort)
      gemini : skip Groq: Gemini → OpenAI (e.g. Groq org quota exhausted)
      none   : Groq only, never fall back
  GEMINI_MODEL      = Gemini model id (default gemini-3.5-flash-lite — not verified live)
Providers whose API key is not set are skipped.

Retries (tenacity): 429, 5xx, connection errors, empty replies and Groq's
json_validate_failed 400. Retry-After is honored (capped); a daily-quota 429 is not retried.
Fallback to the next provider happens on ANY API error (401/403/404/429/5xx, connection,
model retired, ...) except an ordinary 400 bad request, which is a bug in our request.
"""
import logging
import os
import time
from dataclasses import dataclass, field

import openai
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from . import cost_tracker

log = logging.getLogger(__name__)

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "model": "openai/gpt-oss-120b",
        "token_param": "max_completion_tokens",
        # gpt-oss is a reasoning model: reasoning tokens count against the budget
        "extra_body": {"reasoning_effort": "low"},
        "min_tokens": 2048,
        "cost_item": "groq-chat",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "model": "gemini-3.5-flash-lite",
        "token_param": "max_tokens",
        "extra_body": None,
        "min_tokens": 4096,  # leave room for thinking tokens
        "cost_item": "gemini-chat",
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_TEXT_MODEL",
        "model": "gpt-4o-mini",
        "token_param": "max_tokens",
        "extra_body": None,
        "min_tokens": 0,
        "cost_item": "openai-chat",
    },
}

MAX_ATTEMPTS = 4
MAX_RETRY_AFTER = 60.0  # seconds; a longer Retry-After means "come back much later" → fall back
_sleep = time.sleep     # tests patch this

_clients: dict[str, openai.OpenAI] = {}


class LLMUnavailable(RuntimeError):
    """No configured provider could answer."""


class EmptyResponse(RuntimeError):
    """Provider returned no content (e.g. reasoning used the whole token budget)."""


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    fallback: bool  # True if a provider other than the first choice answered
    failures: list[str] = field(default_factory=list)  # "groq: AuthenticationError", ...

    def fallback_note(self) -> str:
        """'' when the first choice answered, else e.g. 'gemini (groq: RateLimitError)'."""
        if not self.fallback:
            return ""
        return f"{self.provider} ({', '.join(self.failures)})" if self.failures else self.provider


def _client(provider: str) -> openai.OpenAI:
    if provider not in _clients:
        cfg = PROVIDERS[provider]
        _clients[provider] = openai.OpenAI(
            api_key=os.environ[cfg["key_env"]],
            base_url=cfg["base_url"],
            max_retries=0,  # tenacity below is the only retry layer
            timeout=120,
        )
    return _clients[provider]


def provider_chain() -> list[str]:
    primary = os.environ.get("METADATA_PROVIDER", "groq").strip().lower() or "groq"
    if primary not in PROVIDERS:
        log.warning(f"Unknown METADATA_PROVIDER={primary!r}, using groq")
        primary = "groq"
    fallback_mode = os.environ.get("GROQ_FALLBACK", "auto").strip().lower() or "auto"
    if primary == "groq":
        if fallback_mode == "gemini":
            chain = ["gemini", "openai"]
        elif fallback_mode == "none":
            chain = ["groq"]
        else:
            chain = ["groq", "gemini", "openai"]
    elif primary == "gemini":
        chain = ["gemini", "openai"]
    else:
        chain = [primary]
    return [p for p in chain if os.environ.get(PROVIDERS[p]["key_env"])]


def is_daily_quota(exc: BaseException) -> bool:
    if not isinstance(exc, openai.RateLimitError):
        return False
    text = str(exc).lower().replace(" ", "")
    return any(m in text for m in ("perday", "(tpd)", "(rpd)", "daily"))


def _retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    value = resp.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, openai.RateLimitError):
        if is_daily_quota(exc):
            return False
        ra = _retry_after(exc)
        return ra is None or ra <= MAX_RETRY_AFTER
    if isinstance(exc, (openai.InternalServerError, openai.APIConnectionError, EmptyResponse)):
        return True  # 5xx (500/502/503) and network/timeouts
    if isinstance(exc, openai.BadRequestError) and "json_validate_failed" in str(exc):
        return True  # Groq JSON mode: model produced invalid JSON, a resample usually works
    return False


def _should_fall_back(exc: BaseException) -> bool:
    """Any provider-side problem → next provider; only an ordinary 400 (our bug) is raised."""
    if isinstance(exc, openai.BadRequestError):
        return "json_validate_failed" in str(exc)
    return isinstance(exc, (openai.APIStatusError, openai.APIConnectionError, EmptyResponse))


def _wait(state: RetryCallState) -> float:
    exc = state.outcome.exception() if state.outcome else None
    ra = _retry_after(exc) if exc else None
    if ra is not None:
        return min(max(ra, 0.0), MAX_RETRY_AFTER)
    return min(2.0 * 2 ** (state.attempt_number - 1), 30.0)


def _call_once(provider: str, messages: list[dict], max_tokens: int, temperature: float, json_mode: bool) -> str:
    cfg = PROVIDERS[provider]
    kwargs = {
        "model": os.environ.get(cfg["model_env"]) or cfg["model"],
        "messages": messages,
        "temperature": temperature,
        cfg["token_param"]: max(max_tokens, cfg["min_tokens"]),
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if cfg["extra_body"]:
        kwargs["extra_body"] = cfg["extra_body"]
    response = _client(provider).chat.completions.create(**kwargs)
    cost_tracker.record(cfg["cost_item"])
    content = response.choices[0].message.content
    if not content:
        raise EmptyResponse(f"{provider} returned empty content")
    return content.strip()


def chat(messages: list[dict], *, max_tokens: int = 700, temperature: float = 0.3, json_mode: bool = False) -> Completion:
    chain = provider_chain()
    if not chain:
        raise LLMUnavailable(
            "No LLM provider key set (need GROQ_API_KEY or GEMINI_API_KEY, or OPENAI_API_KEY with METADATA_PROVIDER=openai)"
        )
    last_exc: BaseException | None = None
    failures: list[str] = []
    for i, provider in enumerate(chain):
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(MAX_ATTEMPTS),
            wait=_wait,
            sleep=lambda s: _sleep(s),
            reraise=True,
            before_sleep=lambda st, p=provider: log.warning(
                f"LLM {p} attempt {st.attempt_number} failed ({type(st.outcome.exception()).__name__}), retrying"
            ),
        )
        try:
            text = retrying(_call_once, provider, messages, max_tokens, temperature, json_mode)
            cfg = PROVIDERS[provider]
            return Completion(
                text, provider, os.environ.get(cfg["model_env"]) or cfg["model"], fallback=i > 0, failures=failures
            )
        except Exception as e:  # noqa: BLE001 — decide below whether to fall back
            last_exc = e
            if i + 1 < len(chain) and _should_fall_back(e):
                reason = "daily quota" if is_daily_quota(e) else type(e).__name__
                failures.append(f"{provider}: {reason}")
                log.warning(f"LLM {provider} unavailable ({reason}) — falling back to {chain[i + 1]}")
                continue
            raise
    raise LLMUnavailable(str(last_exc))  # pragma: no cover — loop always returns or raises
