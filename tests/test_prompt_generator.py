import shutil
from datetime import date
from pathlib import Path

from src import llm_client, prompt_generator

ROOT = Path(__file__).parent.parent


def _setup(tmp_path):
    shutil.copy(ROOT / "config" / "niches.yaml", tmp_path / "niches.yaml")
    return tmp_path / "niches.yaml", tmp_path / "niche_usage_log.json"


def test_llm_failure_uses_base_prompt_and_notes(monkeypatch, tmp_path):
    niches, log_path = _setup(tmp_path)

    def down(*a, **k):
        raise llm_client.LLMUnavailable("all providers down")

    monkeypatch.setattr(llm_client, "chat", down)
    out = prompt_generator.generate_prompts(niches, log_path, 2, date(2026, 12, 1), persist=False)
    assert len(out) == 2 and all("photorealistic" in p for p, _ in out)
    assert len(prompt_generator.last_notes) == 2
    assert "used unexpanded base prompt" in prompt_generator.last_notes[0]
    assert not (tmp_path / "subject_usage_log.json").exists()  # persist=False: nothing written


def test_fallback_provider_noted_and_persisted(monkeypatch, tmp_path):
    niches, log_path = _setup(tmp_path)
    monkeypatch.setattr(
        llm_client, "chat",
        lambda *a, **k: llm_client.Completion("expanded", "gemini", "m", True, ["groq: RateLimitError"]),
    )
    prompt_generator.generate_prompts(niches, log_path, 1, date(2026, 12, 1))
    assert len(prompt_generator.last_notes) == 1
    assert prompt_generator.last_notes[0].endswith("via fallback provider gemini (groq: RateLimitError)")
    assert (tmp_path / "subject_usage_log.json").exists()
