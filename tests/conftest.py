import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import cost_tracker, llm_client  # noqa: E402

_ENV = (
    "METADATA_PROVIDER", "GROQ_FALLBACK", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
    "GROQ_MODEL", "GEMINI_MODEL", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
    "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "REALESRGAN_WEIGHTS",
    "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET", "GOOGLE_OAUTH_REFRESH_TOKEN", "GOOGLE_DRIVE_FOLDER_ID",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    llm_client._clients.clear()
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    cost_tracker.reset()
    yield
    cost_tracker.reset()
    llm_client._clients.clear()
