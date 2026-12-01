"""run_pipeline with every external step mocked: checks cost + review-note wiring only."""
import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-dummy")  # image_generator builds OpenAI() at import
pipeline = pytest.importorskip("src.pipeline")  # needs paramiko (requirements.txt)

from src import cost_tracker  # noqa: E402


def test_pipeline_collects_costs_and_notes(monkeypatch, tmp_path):
    root = Path(__file__).parent.parent
    (tmp_path / "config").mkdir()
    shutil.copy(root / "config" / "settings.yaml", tmp_path / "config" / "settings.yaml")
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)  # never touches repo data/*.json
    monkeypatch.setenv("DAILY_QUOTA_OVERRIDE", "1")

    p = pipeline
    monkeypatch.setattr(p.google_drive_uploader, "create_run_folder", lambda d: (None, None))
    monkeypatch.setattr(p.prompt_generator, "generate_prompts",
                        lambda *a, **k: [("prompt A", "Niche A"), ("prompt B", "Niche B")])
    monkeypatch.setattr(p.prompt_generator, "update_usage_log", lambda *a, **k: None)

    def gen(prompt):
        cost_tracker.record("gpt-image-2")
        return b"img"

    def save(img, prompt, niche, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"0800{len(list(out_dir.iterdir()))}_{niche[-1].lower()}.png"
        path.write_bytes(img)
        return path

    monkeypatch.setattr(p.image_generator, "generate_image", gen)
    monkeypatch.setattr(p.image_generator, "save_generated", save)

    def qc(path, rejected):
        if "_a" in path.name:
            p.qc_checker.last_reason = "too soft/blurry (sharpness=90.0 < 140)"
            return False
        p.qc_checker.last_reason = ""
        return True

    monkeypatch.setattr(p.qc_checker, "check", qc)
    monkeypatch.setattr(p.qc_checker, "check_post_upscale", lambda path, rej: True)

    def up(src, dst):
        p.upscaler.last_stats = {"backend": "local", "seconds": 400.0,
                                 "saturation": {"factor": 0.94, "before": (120, 0.184), "after": (115, 0.172)}}
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"jpg")
        return dst

    monkeypatch.setattr(p.upscaler, "upscale", up)
    monkeypatch.setattr(p.metadata_writer, "write",
                        lambda *a, **k: {"provider": "gemini", "fallback": True, "keywords": 27,
                                         "attempts": 3, "title_len": 50, "exiftool": "missing"})
    captured = {}
    monkeypatch.setattr(p.report, "write", lambda results, log, notes: captured.update(results=results, notes=notes))
    monkeypatch.setattr(p.telegram_notifier, "send_report",
                        lambda results, d, link, notes: captured.update(tg_notes=notes))

    p.run_pipeline()

    results, notes = captured["results"], captured["notes"]
    assert len(results["ok"]) == 1
    assert results["failed"] == [{"niche": "Niche A", "error": "QC failed: too soft/blurry (sharpness=90.0 < 140)"}]
    assert cost_tracker.counts() == {"gpt-image-2": 2}  # QC-rejected image still billed
    text = notes.format_text()
    for expected in ("SFTP upload skipped", "Google Drive backup skipped", "Telegram skipped",
                     "quota overridden to 1", "QC rejected: too soft", "upscale local 400s",
                     "saturation reduced x0.94", "fallback provider gemini", "keywords 27/30",
                     "exiftool not found"):
        assert expected in text, expected
    assert captured["tg_notes"] is notes
