import json
import random
import shutil
from datetime import date
from pathlib import Path

import pytest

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


# ---------------------------------------------------------------- niche selection (3 niches)
def _niches():
    return prompt_generator.load_niches(ROOT / "config" / "niches.yaml")


def test_config_has_three_text_free_niches():
    names = [n["name"] for n in _niches()]
    assert names == ["Abstract Color Texture", "Authentic Cultural Scenes", "Sustainable Sophistication"]
    for n in _niches():
        assert len(n["base_prompts"]) >= 5
        text = " ".join(n["base_prompts"]).lower()
        for banned in ("no people", "gauge", "dial", "label ", "signage", "screen", "microscope", "loom"):
            assert banned not in text, (n["name"], banned)


@pytest.mark.parametrize("seed", range(20))
def test_selection_never_empty_with_all_on_cooldown(seed):
    random.seed(seed)
    niches = _niches()
    log = {"2026-11-30": [n["name"] for n in niches]}  # all three used 2 days ago (cooldown 4)
    picked = prompt_generator._select_niches(niches, log, date(2026, 12, 2), 4)
    assert len(picked) == 4
    assert len({n["name"] for n in picked[:3]}) == 3  # every niche once before any repeat


@pytest.mark.parametrize("seed", range(20))
def test_fresh_niche_first_then_cooldown_niches_fill(seed):
    random.seed(seed)
    niches = _niches()
    log = {"2026-11-30": ["Abstract Color Texture", "Authentic Cultural Scenes"]}
    picked = [n["name"] for n in prompt_generator._select_niches(niches, log, date(2026, 12, 2), 4)]
    assert picked[0] == "Sustainable Sophistication"
    assert set(picked[:3]) == {n["name"] for n in niches}  # no longer 4x the only fresh niche


def test_selection_ignores_removed_niches_in_logs_and_insights(tmp_path, monkeypatch):
    """data/*.json still name Retrofuturism etc.; they must neither crash nor be selected."""
    niches_path, log_path = _setup(tmp_path)
    if (ROOT / "data" / "subject_usage_log.json").exists():
        shutil.copy(ROOT / "data" / "subject_usage_log.json", tmp_path)  # a copy; repo data is never written
    log_path.write_text(json.dumps({
        "2026-11-06": ["Retrofuturism", "Retrofuturism", "Retrofuturism"],
        "2026-11-04": ["Scientific Research Equipment", "Technical/Industrial Trades"],
    }))
    insights = {
        "updated": "2026-11-30",
        "terms": {
            "Retrofuturism": {"t": {"human": 5000, "ai": 10, "human_undisc": 100}},
            "Technical/Industrial Trades": {"t": {"human": 5000, "ai": 10, "human_undisc": 100}},
            "Abstract Color Texture": {"t": {"human": 5000, "ai": 4000, "human_undisc": 4000}},
            "Sustainable Sophistication": {"t": {"human": 5000, "ai": 1000, "human_undisc": 2000}},
        },
    }
    (tmp_path / "market_insights.json").write_text(json.dumps(insights))
    monkeypatch.setattr(llm_client, "chat", lambda *a, **k: llm_client.Completion("x", "groq", "m", False))
    out = prompt_generator.generate_prompts(niches_path, log_path, 4, date(2026, 12, 2))
    current = {n["name"] for n in _niches()}
    assert len(out) == 4 and all(name in current for _, name in out)
    subj = json.loads((tmp_path / "subject_usage_log.json").read_text())
    assert any(k in current for k in subj)


def test_multipliers_only_for_current_niches():
    from src import market_insights

    insights = {
        "updated": "2026-11-30",
        "terms": {
            "Retrofuturism": {"t": {"human": 5000, "ai": 0, "human_undisc": 0}},
            "Abstract Color Texture": {"t": {"human": 5000, "ai": 2500, "human_undisc": 2500}},
            "Sustainable Sophistication": {"t": {"human": 5000, "ai": 1000, "human_undisc": 1000}},
        },
    }
    m = market_insights.niche_multipliers(insights, date(2026, 12, 1),
                                          names={"Abstract Color Texture", "Sustainable Sophistication"})
    assert set(m) == {"Abstract Color Texture", "Sustainable Sophistication"}
    assert m["Sustainable Sophistication"] > 1 > m["Abstract Color Texture"]


def test_blocked_terms_match_whole_words_only():
    assert prompt_generator._sanitize("commercial stock photography of a pineapple") == (
        "commercial stock photography of a pineapple"
    )
    assert prompt_generator._sanitize("a Disney style castle") == "a style castle"
    _, _, kw = prompt_generator.sanitize_metadata("t", "d", ["pineapple", "special", "apple", "lego bricks"])
    assert kw == ["pineapple", "special"]
