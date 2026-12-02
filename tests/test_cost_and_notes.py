import pytest

from src import cost_tracker, report, telegram_notifier
from src.review_notes import ReviewNotes


def test_usage_tracker_is_free_and_counts_neurons():
    cost_tracker.record("cloudflare-flux", 4)  # incl. QC-rejected images
    cost_tracker.record("groq-chat", 6)
    cost_tracker.record("gemini-chat")
    cost_tracker.record_upscale(150.4)
    cost_tracker.record_upscale(160.0)
    assert cost_tracker.neurons() == 4 * cost_tracker.NEURONS_PER_IMAGE == 1320
    assert cost_tracker.counts() == {"cloudflare-flux": 4, "groq-chat": 6, "gemini-chat": 1, "upscale-seconds": 310}
    assert cost_tracker.summary() == "$0.00 (FLUX x4 ~1320/10000 neurons est. (13.2%), groq x6, gemini x1, upscale 310s)"
    cost_tracker.reset()
    assert cost_tracker.counts() == {} and cost_tracker.summary().startswith("$0.00 (FLUX x0 ~0/10000")
    for paid in ("gpt-image-2", "replicate-esrgan", "openai-chat", "unknown"):
        with pytest.raises(KeyError):
            cost_tracker.record(paid)


def test_neuron_budget_for_a_full_run():
    """quota 3 + spare 1, every image regenerated once after an NSFW soften-retry: under 1/3 of 10k/day."""
    cost_tracker.record("cloudflare-flux", 8)
    assert cost_tracker.neurons() / cost_tracker.CLOUDFLARE_DAILY_NEURONS <= 0.3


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
    assert ReviewNotes().format_text() == "Review notes: none" and not ReviewNotes()
    assert ReviewNotes().format_html() == ""


def test_report_uses_tracker_and_notes(tmp_path):
    cost_tracker.record("cloudflare-flux", 2)
    results = {"ok": ["a.jpg"], "failed": [{"niche": "N", "error": "QC failed: too soft"}]}
    text = report.build_text(results, "2026-12-01", _notes())
    assert "Cost      : $0.00 (FLUX x2 ~660/10000 neurons est. (6.6%))" in text
    assert "FAIL [N]: QC failed: too soft" in text and "Review notes:" in text
    log = tmp_path / "logs" / "pipeline.log"
    report.write(results, log, _notes())
    assert "Review notes" in log.read_text()


def _html_ok(text: str) -> bool:
    """No split tag/entity and balanced <b>/<a> — what Telegram's HTML parser needs."""
    import re

    if re.search(r"<[^>]*$", text) or re.search(r"&[a-z#0-9]*$", text):
        return False
    if re.search(r"&(?![a-z]+;|#\d+;)", text):
        return False
    return all(text.count(f"<{t}") == text.count(f"</{t}>") for t in ("b", "a"))


def test_telegram_caption_order_and_caps():
    cost_tracker.record("cloudflare-flux", 3)
    results = {"ok": ["a"], "failed": [{"niche": "N<1>", "error": "x" * 500}]}
    cap = telegram_notifier._build_caption(results, "2026-12-01")
    assert "Cost: $0.00 (FLUX x3 ~990/10000 neurons est." in cap and "N&lt;1&gt;" in cap
    assert cap.index("Cost") < cap.index("Failed") and "Drive" not in cap
    fail_line = [l for l in cap.splitlines() if l.startswith("• ")][0]
    assert len(telegram_notifier.to_plain(fail_line)) <= telegram_notifier.FAIL_LINE_MAX
    assert _html_ok(cap)


def test_caption_with_many_failures_drops_whole_lines():
    failed = [{"niche": f"Niche<{i}>", "error": "QC failed: S>200 & <b>bold</b> " + "y" * 60} for i in range(40)]
    cap = telegram_notifier._build_caption({"ok": [], "failed": failed}, "d")
    assert len(cap) <= telegram_notifier.CAPTION_LIMIT
    assert "more" in cap.splitlines()[-1] and "Cost: $0.00" in cap
    assert _html_ok(cap)


def test_safe_truncate_never_splits_markup():
    t = telegram_notifier._safe_truncate
    s = "<b>head</b>\n" + "a &amp; b " * 50 + '<a href="https://x">link text</a>'
    for limit in range(20, len(s), 7):
        out = t(s, limit)
        assert len(out) <= limit and _html_ok(out), (limit, out[-40:])
    cut_inside_bold = t("<b>" + "z" * 100 + "</b>", 50)
    assert "<b>" not in cut_inside_bold and _html_ok(cut_inside_bold)


def test_review_notes_html_limit():
    n = ReviewNotes()
    for i in range(100):
        n.add(f"img{i}", "post-upscale QC rejected: oversaturated (mean=160.0, frac=19.0%) S>200 & <x>")
    h = n.format_html(500)
    assert len(h) <= 500 and h.splitlines()[-1].startswith("… +") and _html_ok(h)
    assert "&lt;x&gt;" in h


def test_plan_messages_split_and_limits():
    cost_tracker.record("cloudflare-flux", 3)
    cap = telegram_notifier._build_caption({"ok": ["a"], "failed": []}, "d")
    small = _notes()
    assert telegram_notifier.plan_messages(cap, small, has_photo=True) == [
        ("photo", cap + "\n\n" + small.format_html())
    ]
    big = ReviewNotes()
    for i in range(300):
        big.add(f"img{i}", "x>y " * 20)
    parts = telegram_notifier.plan_messages(cap, big, has_photo=True)
    assert [k for k, _ in parts] == ["photo", "message"]
    assert len(parts[0][1]) <= 1024 and len(parts[1][1]) <= 4096
    assert all(_html_ok(t) for _, t in parts)
    only = telegram_notifier.plan_messages(cap, big, has_photo=False)
    assert only[0][0] == "message" and len(only[0][1]) <= 4096 and _html_ok(only[0][1])


def test_html_failure_resends_plain_text(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    sent = []

    def fake_send(chat_id, text, parse_mode="HTML"):
        sent.append((parse_mode, text))
        if parse_mode == "HTML":
            raise RuntimeError("400 Bad Request for url https://api.telegram.org/bot123:SECRET/sendMessage")

    logged = []
    monkeypatch.setattr(telegram_notifier, "_send_message", fake_send)
    monkeypatch.setattr(telegram_notifier.log, "warning", lambda m: logged.append(m))
    telegram_notifier.send_report({"ok": [], "failed": [{"niche": "N", "error": "S>200"}]}, "d", _notes())
    assert [pm for pm, _ in sent] == ["HTML", None]
    assert "<b>" not in sent[1][1] and "S>200" in sent[1][1]
    assert logged and "SECRET" not in logged[0]


def test_telegram_skips_without_creds(monkeypatch):
    called = []
    monkeypatch.setattr(telegram_notifier, "_send_message", lambda *a: called.append(a))
    telegram_notifier.send_report({"ok": [], "failed": []}, "d", _notes())
    assert called == []


def test_report_with_no_notes_says_none():
    for notes in (None, ReviewNotes()):
        text = report.build_text({"ok": ["a.jpg"], "failed": []}, "d", notes)
        assert text.endswith("Review notes: none") and "Review notes:\n" not in text


def test_send_documents_sends_each_original_and_survives_failures(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    good, boom, big = (tmp_path / n for n in ("a.jpg", "b.jpg", "c.jpg"))
    for f in (good, boom, big):
        f.write_bytes(b"x")
    monkeypatch.setattr(telegram_notifier, "DOCUMENT_MAX_BYTES", 0)  # everything "too big" ...
    sent, logged = [], []
    monkeypatch.setattr(telegram_notifier.log, "warning", lambda m: logged.append(m))
    assert telegram_notifier.send_documents([str(good)]) == 0 and "over 49 MB" in logged[0]

    monkeypatch.setattr(telegram_notifier, "DOCUMENT_MAX_BYTES", 10)

    def fake(chat_id, path, caption):
        if path.name == "b.jpg":
            raise RuntimeError("500 for url https://api.telegram.org/bot123:SECRET/sendDocument")
        sent.append((chat_id, path.name, caption))

    errors = []
    monkeypatch.setattr(telegram_notifier, "_send_document", fake)
    monkeypatch.setattr(telegram_notifier.log, "error", lambda m: errors.append(m))
    n = telegram_notifier.send_documents([str(good), str(boom), str(tmp_path / "gone.jpg"), str(big)])
    assert n == 2 and [s[1] for s in sent] == ["a.jpg", "c.jpg"] and sent[0][2] == "Original: a.jpg"
    assert errors and "SECRET" not in errors[0]


def test_send_documents_skips_without_creds(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(telegram_notifier, "_send_document", lambda *a: called.append(a))
    assert telegram_notifier.send_documents([str(tmp_path / "a.jpg")]) == 0 and not called
