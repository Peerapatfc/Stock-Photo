import json

import httpx
import openai
import pytest

from src import llm_client, metadata_writer


def _meta(n_kw: int, title="Copper pipe fittings on a workbench") -> str:
    return json.dumps({"title": title, "description": "d", "keywords": [f"kw{i}" for i in range(n_kw)]})


def _script(monkeypatch, texts, provider="groq", fallback=False):
    calls = []

    def fake_chat(messages, **kw):
        calls.append(kw)
        return llm_client.Completion(texts.pop(0), provider, "m", fallback)

    monkeypatch.setattr(llm_client, "chat", fake_chat)
    return calls


def test_retries_when_too_few_keywords(monkeypatch):
    calls = _script(monkeypatch, [_meta(10), _meta(30)])
    info = {}
    meta = metadata_writer._generate_metadata("prompt", "niche", None, info)
    assert len(meta["keywords"]) == 30
    assert len(calls) == 2 and calls[0]["json_mode"] is True
    assert info["attempts"] == 2


def test_gives_up_after_three_attempts_with_last_result(monkeypatch):
    _script(monkeypatch, [_meta(5), _meta(8), _meta(12)])
    info = {}
    meta = metadata_writer._generate_metadata("p", "n", None, info)
    assert len(meta["keywords"]) == 12 and info["attempts"] == 3


def test_invalid_json_and_fenced_json(monkeypatch):
    _script(monkeypatch, ["not json", "```json\n" + _meta(30) + "\n```"])
    meta = metadata_writer._generate_metadata("p", "n")
    assert len(meta["keywords"]) == 30


def test_write_reports_shortfall_fallback_and_missing_exiftool(monkeypatch, tmp_path):
    long_title = "A" * 80
    _script(monkeypatch, [_meta(26, long_title)], provider="gemini", fallback=True)

    def no_exiftool(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(metadata_writer.subprocess, "run", no_exiftool)
    img = tmp_path / "x.jpg"
    img.write_bytes(b"x")
    info = metadata_writer.write(img, "prompt", "niche", "Me", insights_path=tmp_path / "none.json")
    assert info["keywords"] == 26 and info["exiftool"] == "missing"
    notes = metadata_writer.review(info)
    assert "metadata via fallback provider gemini" in notes
    assert any(n.startswith("keywords 26/30") for n in notes)
    assert any("title 80 chars" in n for n in notes)
    assert any("exiftool not found" in n for n in notes)


def test_blocked_terms_removed_from_keywords(monkeypatch, tmp_path):
    payload = json.dumps({"title": "Loom detail", "description": "d",
                          "keywords": ["loom", "generative AI", "textile"] + [f"k{i}" for i in range(27)]})
    _script(monkeypatch, [payload])
    captured = {}

    def fake_full(image_path, title, description, keywords, prompt, contributor):
        captured["kw"] = keywords
        return True

    monkeypatch.setattr(metadata_writer, "_run_exiftool_full", fake_full)
    info = metadata_writer.write(tmp_path / "x.jpg", "p", "n", "Me", insights_path=tmp_path / "none.json")
    assert "generative AI" not in captured["kw"] and captured["kw"][:2] == ["loom", "textile"]
    assert info["exiftool"] == "full" and metadata_writer.review(info) == ["keywords 29/30 (after 1 attempts)"]


def test_provider_failure_inside_metadata_falls_back_and_is_noted(monkeypatch, tmp_path):
    """Real llm_client: Groq key revoked (401) → Gemini answers → review note says so."""
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    calls = {"groq": 0, "gemini": 0}

    class Fake:
        def __init__(self, provider):
            self.provider = provider
            self.chat = self
            self.completions = self

        def create(self, **kw):
            calls[self.provider] += 1
            if self.provider == "groq":
                req = httpx.Request("POST", "https://example.test")
                raise openai.AuthenticationError("invalid key", response=httpx.Response(401, request=req), body=None)
            msg = type("M", (), {"content": _meta(30)})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    monkeypatch.setattr(llm_client, "_client", lambda p: Fake(p))
    monkeypatch.setattr(metadata_writer, "_run_exiftool_full", lambda *a: True)
    info = metadata_writer.write(tmp_path / "x.jpg", "p", "n", "Me", insights_path=tmp_path / "none.json")
    assert info["provider"] == "gemini" and calls == {"groq": 1, "gemini": 1}
    assert metadata_writer.review(info) == ["metadata via fallback provider gemini (groq: AuthenticationError)"]


def test_metadata_raises_when_all_providers_fail(monkeypatch, tmp_path):
    def down(*a, **k):
        raise llm_client.LLMUnavailable("no provider")

    monkeypatch.setattr(llm_client, "chat", down)
    with pytest.raises(llm_client.LLMUnavailable):  # pipeline's per-image try/except records it
        metadata_writer.write(tmp_path / "x.jpg", "p", "n", "Me", insights_path=tmp_path / "none.json")
