import pytest

from src import cost_tracker, report, telegram_notifier
from src.review_notes import ReviewNotes


def test_cost_tracker_counts_real_calls():
    cost_tracker.record("gpt-image-2", 4)  # incl. QC-rejected images
    cost_tracker.record("replicate-esrgan")
    cost_tracker.record("groq-chat", 6)
    assert cost_tracker.total() == pytest.approx(4 * 0.041 + 0.003)
    b = cost_tracker.breakdown()
    assert "gpt-image-2 x4 $0.164" in b and "replicate-esrgan x1" in b and "groq" not in b
    cost_tracker.reset()
    assert cost_tracker.total() == 0 and cost_tracker.breakdown() == "no paid calls"
    with pytest.raises(KeyError):
        cost_tracker.record("unknown")


def _notes() -> ReviewNotes:
    n = ReviewNotes()
    n.add_run("Adobe Stock SFTP upload skipped (credentials not set)")
    n.add_run("Adobe Stock SFTP upload skipped (credentials not set)")  # deduped
    n.add("Retrofuturism 073231", "QC rejected: excessive neon/filtering (18.4% pixels S>200)")
    n.add("Retrofuturism 073231", "upscale local 412s")
    return n


def test_review_notes_text_and_html():
    n = _notes()
    assert len(n.run) == 1
    text = n.format_text()
    assert "Review notes:" in text and "[Retrofuturism 073231] QC rejected" in text
    assert "; upscale local 412s" in text
    h = n.format_html()
    assert "S&gt;200" in h and "S>200" not in h
    assert ReviewNotes().format_text() == "" and not ReviewNotes()


def test_report_uses_tracker_and_notes(tmp_path):
    cost_tracker.record("gpt-image-2", 2)
    results = {"ok": ["a.jpg"], "failed": [{"niche": "N", "error": "QC failed: too soft"}]}
    text = report.build_text(results, "2026-12-01", _notes())
    assert "Cost      : $0.082 (gpt-image-2 x2 $0.082)" in text
    assert "FAIL [N]: QC failed: too soft" in text and "Review notes:" in text
    log = tmp_path / "logs" / "pipeline.log"
    report.write(results, log, _notes())
    assert "Review notes" in log.read_text()


def test_telegram_caption_and_split():
    cost_tracker.record("gpt-image-2", 3)
    results = {"ok": ["a"], "failed": [{"niche": "N<1>", "error": "x" * 500}]}
    cap = telegram_notifier._build_caption(results, "2026-12-01", "https://drive/x?a=1&b=2")
    assert "$0.123" in cap and "N&lt;1&gt;" in cap and "x" * 201 not in cap
    assert 'href="https://drive/x?a=1&amp;b=2"' in cap

    notes_html = _notes().format_html()
    short = telegram_notifier.plan_messages(cap, notes_html, has_photo=True)
    assert short == [("photo", cap + "\n\n" + notes_html)]

    big = notes_html + ("\n- " + "&gt;" * 1000)
    parts = telegram_notifier.plan_messages(cap, big, has_photo=True)
    assert [k for k, _ in parts] == ["photo", "message"]
    assert len(parts[0][1]) <= 1024 and len(parts[1][1]) <= 4096
    assert parts[1][1].endswith("(truncated)") and "&g\n" not in parts[1][1]

    only = telegram_notifier.plan_messages(cap, notes_html, has_photo=False)
    assert only[0][0] == "message"


def test_telegram_skips_without_creds(monkeypatch):
    called = []
    monkeypatch.setattr(telegram_notifier, "_send_message", lambda *a: called.append(a))
    telegram_notifier.send_report({"ok": [], "failed": []}, "d", None, _notes())
    assert called == []
