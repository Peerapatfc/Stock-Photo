"""run_pipeline with every external step mocked: cost, review-note and manual-run wiring."""
import shutil
from pathlib import Path

import pytest

pipeline = pytest.importorskip("src.pipeline")  # needs paramiko (requirements.txt)

from src import cost_tracker  # noqa: E402


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Mock every side effect; returns (run_fn, calls). Image 'A' fails QC, others pass."""
    root = Path(__file__).parent.parent
    (tmp_path / "config").mkdir()
    shutil.copy(root / "config" / "settings.yaml", tmp_path / "config" / "settings.yaml")
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)  # never touches repo data/*.json
    for k in ("DAILY_QUOTA_OVERRIDE", "SKIP_SFTP_UPLOAD", "ADOBE_STOCK_SFTP_USER", "ADOBE_STOCK_SFTP_PASS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")

    p = pipeline
    calls: dict = {"uploads": [], "usage_log": [], "gen_kwargs": None}

    def gen_prompts(niches, log_path, n, today, **kw):
        calls["gen_kwargs"] = kw
        calls["n_prompts"] = n
        p.prompt_generator.last_notes[:] = ["prompt expansion [Niche B] failed (LLMUnavailable) — used unexpanded base prompt"]
        return [("prompt A", "Niche A")] + [(f"prompt {c}", f"Niche {c}") for c in "BCDEF"]

    monkeypatch.setattr(p.prompt_generator, "generate_prompts", gen_prompts)
    monkeypatch.setattr(p.prompt_generator, "update_usage_log", lambda *a, **k: calls["usage_log"].append(a))
    monkeypatch.setattr(p.adobe_stock_uploader, "upload", lambda path, u, pw: calls["uploads"].append(path))

    def gen(prompt):
        cost_tracker.record("cloudflare-flux")
        return b"img"

    def save(img, prompt, niche, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"0800{len(list(out_dir.iterdir()))}_{niche[-1].lower()}.jpg"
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

    def up(src, dst, long_side=None):
        calls["long_side"] = long_side
        p.upscaler.last_stats = {"backend": "local", "seconds": 400.0,
                                 "saturation": {"factor": 0.94, "before": (120, 0.184), "after": (115, 0.172)}}
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"jpg")
        return dst

    monkeypatch.setattr(p.upscaler, "upscale", up)
    monkeypatch.setattr(p.metadata_writer, "write",
                        lambda *a, **k: {"provider": "gemini", "fallback": True, "fallback_note": "gemini (groq: RateLimitError)",
                                         "keywords": 27, "attempts": 3, "title_len": 50, "exiftool": "missing"})
    monkeypatch.setattr(p.report, "write", lambda results, log, notes: calls.update(results=results, notes=notes))
    monkeypatch.setattr(p.telegram_notifier, "send_report",
                        lambda results, d, notes: calls.update(tg_notes=notes, tg_results=results))

    def go():
        p.run_pipeline()
        return calls

    go.calls = calls
    return go


def test_manual_quota_run_collects_costs_and_notes(monkeypatch, run):
    monkeypatch.setenv("DAILY_QUOTA_OVERRIDE", "1")
    calls = run()
    results, notes = calls["results"], calls["notes"]
    assert len(results["ok"]) == 1
    assert results["failed"] == [{"niche": "Niche A", "error": "QC failed: too soft/blurry (sharpness=90.0 < 140)"}]
    assert cost_tracker.counts() == {"cloudflare-flux": 2}  # QC-rejected image still used neurons
    assert calls["long_side"] == pipeline._load_settings()["upscale_long_side"]
    text = notes.format_text()
    for expected in ("SFTP upload skipped (credentials not set)", "Telegram skipped",
                     "manual run: quota 1", "used unexpanded base prompt", "QC rejected: too soft",
                     "upscale local 400s", "saturation reduced x0.94",
                     "fallback provider gemini (groq: RateLimitError)", "keywords 27/30", "exiftool not found",
                     "FLUX output: glance at each image"):
        assert expected in text, expected
    assert calls["tg_notes"] is notes
    # manual run: usage logs untouched
    assert calls["gen_kwargs"] == {"persist": False} and calls["usage_log"] == []


def test_override_is_capped_at_configured_quota(monkeypatch, run):
    monkeypatch.setenv("DAILY_QUOTA_OVERRIDE", "99")
    calls = run()
    quota = pipeline._load_settings()["daily_quota"]
    assert len(calls["results"]["ok"]) == quota
    assert f"manual run: quota {quota}" in calls["notes"].format_text()


def test_skip_upload_input_blocks_sftp(monkeypatch, run):
    monkeypatch.setenv("ADOBE_STOCK_SFTP_USER", "u")
    monkeypatch.setenv("ADOBE_STOCK_SFTP_PASS", "p")
    monkeypatch.setenv("SKIP_SFTP_UPLOAD", "true")
    calls = run()
    assert calls["uploads"] == [] and "skipped (SKIP_SFTP_UPLOAD)" in calls["notes"].format_text()


def test_scheduled_run_unchanged(monkeypatch, run):
    monkeypatch.setenv("ADOBE_STOCK_SFTP_USER", "u")
    monkeypatch.setenv("ADOBE_STOCK_SFTP_PASS", "p")
    monkeypatch.setenv("SKIP_SFTP_UPLOAD", "")  # what the workflow passes on schedule
    calls = run()
    quota = pipeline._load_settings()["daily_quota"]
    assert len(calls["uploads"]) == quota
    assert calls["gen_kwargs"] == {"persist": True} and len(calls["usage_log"]) == 1
    assert "manual run" not in calls["notes"].format_text()


def test_stops_early_without_image_generation_creds(monkeypatch, run):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN")
    with pytest.raises(SystemExit, match="CLOUDFLARE_ACCOUNT_ID/CLOUDFLARE_API_TOKEN not set"):
        run()


def test_quota_exhausted_stops_at_once_reports_and_fails(monkeypatch, run):
    """4006 on the first call: no further calls, report + Telegram still sent, usage log untouched, red exit."""
    attempts = []

    def exhausted(prompt):
        attempts.append(prompt)
        raise pipeline.image_generator.QuotaExhausted("code 4006")

    monkeypatch.setattr(pipeline.image_generator, "generate_image", exhausted)
    with pytest.raises(SystemExit, match="produced 0 images"):
        run()
    calls = run.calls
    assert len(attempts) == 1  # not looping over the remaining prompts
    assert "tg_notes" in calls and calls["tg_results"]["ok"] == []
    assert calls["usage_log"] == []
    assert "Cloudflare daily free neuron quota exhausted (resets 00:00 UTC) — no images generated" in (
        calls["notes"].format_text()
    )


def test_quota_exhausted_after_some_images_keeps_them(monkeypatch, run):
    n = {"calls": 0}
    real_gen = pipeline.image_generator.generate_image

    def gen(prompt):
        n["calls"] += 1
        if n["calls"] > 2:  # prompt A (QC-rejected) and B succeed, then quota runs out
            raise pipeline.image_generator.QuotaExhausted("code 4006")
        return real_gen(prompt)

    monkeypatch.setattr(pipeline.image_generator, "generate_image", gen)
    calls = run()  # 1 image produced → no SystemExit
    assert len(calls["results"]["ok"]) == 1 and n["calls"] == 3
    assert "stopped generating early" in calls["notes"].format_text()
    assert len(calls["usage_log"]) == 1


def test_zero_images_fails_the_run_after_telegram(monkeypatch, run):
    monkeypatch.setattr(pipeline.qc_checker, "check", lambda path, rej: False)
    with pytest.raises(SystemExit):
        run()
    assert run.calls["tg_results"]["ok"] == [] and run.calls["usage_log"] == []


def test_vision_qc_reject_skips_upscale_and_is_reported(monkeypatch, run):
    monkeypatch.setenv("DAILY_QUOTA_OVERRIDE", "1")
    seen = []

    def vision(path, rejected):
        seen.append(path.name)
        if "_b" in path.name:
            pipeline.vision_qc.last_reason = "vision QC: lettering (label text)"
            pipeline.vision_qc.last_notes[:] = []
            return False
        pipeline.vision_qc.last_reason = ""
        pipeline.vision_qc.last_notes[:] = ["vision QC: possible malformed objects"]
        return True

    monkeypatch.setattr(pipeline.vision_qc, "check", vision)
    calls = run()
    assert len(calls["results"]["ok"]) == 1
    errors = [f["error"] for f in calls["results"]["failed"]]
    assert "QC failed: vision QC: lettering (label text)" in errors
    text = calls["notes"].format_text()
    assert "QC rejected: vision QC: lettering" in text and "possible malformed objects" in text
    assert len(seen) == 2  # image A failed pixel QC first and never reached vision QC


def test_upscaled_artifact_reject_is_reported_and_not_kept(monkeypatch, run):
    monkeypatch.setenv("DAILY_QUOTA_OVERRIDE", "1")

    def artifacts(path, rejected):
        if "_b" in path.name:
            pipeline.vision_qc.last_reason = "vision QC: artifacts (melted jar rim)"
            return False
        pipeline.vision_qc.last_reason = ""
        return True

    monkeypatch.setattr(pipeline.vision_qc, "check_upscaled", artifacts)
    calls = run()
    assert len(calls["results"]["ok"]) == 1 and "_b" not in calls["results"]["ok"][0]
    assert "post-upscale QC failed: vision QC: artifacts (melted jar rim)" in [f["error"] for f in calls["results"]["failed"]]
    assert "vision QC: artifacts" in calls["notes"].format_text()
