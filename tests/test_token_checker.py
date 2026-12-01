"""token_checker: free-stack requirements only, presence checks, no network for required checks."""
import pytest

from src import token_checker


@pytest.fixture
def no_optional(monkeypatch):
    monkeypatch.setattr(token_checker, "_check_google_drive", lambda: (False, "not set"))
    monkeypatch.setattr(token_checker, "_check_telegram", lambda: (False, "not set"))


def _all_required(monkeypatch, tmp_path):
    weights = tmp_path / "realesr-general-x4v3.pth"
    weights.write_bytes(b"w")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("REALESRGAN_WEIGHTS", str(weights))


def test_all_free_creds_pass(monkeypatch, tmp_path, no_optional):
    _all_required(monkeypatch, tmp_path)
    assert token_checker.run_checks() is True


@pytest.mark.parametrize("missing", ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "GROQ_API_KEY", "REALESRGAN_WEIGHTS"])
def test_missing_required_fails(monkeypatch, tmp_path, no_optional, missing):
    _all_required(monkeypatch, tmp_path)
    monkeypatch.delenv(missing)
    assert token_checker.run_checks() is False


def test_image_gen_message_is_clear(monkeypatch):
    ok, msg = token_checker._check_image_gen()
    assert not ok and "CLOUDFLARE_ACCOUNT_ID" in msg and "CLOUDFLARE_API_TOKEN" in msg


def test_gemini_alone_is_enough_and_openai_is_not(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-paid")
    assert token_checker._check_llm()[0] is False  # OpenAI key no longer counts
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert token_checker._check_llm() == (True, "providers: gemini")


def test_weights_path_must_exist(monkeypatch, tmp_path):
    monkeypatch.setenv("REALESRGAN_WEIGHTS", str(tmp_path / "nope.pth"))
    ok, msg = token_checker._check_upscaler()
    assert not ok and "not found" in msg


def test_no_paid_checks_left():
    assert not hasattr(token_checker, "_check_openai") and not hasattr(token_checker, "_check_replicate")
