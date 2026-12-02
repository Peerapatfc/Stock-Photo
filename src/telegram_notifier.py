import html
import logging
import os
import re
from pathlib import Path

from . import cost_tracker
from .review_notes import ReviewNotes

log = logging.getLogger(__name__)

_API = "https://api.telegram.org/bot{token}/{method}"
CAPTION_LIMIT = 1024   # Telegram sendPhoto caption
MESSAGE_LIMIT = 4096   # Telegram sendMessage text
FAIL_LINE_MAX = 80     # plain-text chars per failure line in the caption
DOCUMENT_MAX_BYTES = 49 * 1024 * 1024  # Telegram bot upload limit is 50 MB

_TAG = re.compile(r"<[^>]*>")


def creds_available() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN")) and bool(os.environ.get("TELEGRAM_CHAT_ID"))


_creds_available = creds_available  # backward-compatible name


def _cap(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def to_plain(text: str) -> str:
    """HTML caption → plain text (for the parse_mode-less resend)."""
    return html.unescape(_TAG.sub("", text))


def _safe_truncate(text: str, limit: int) -> str:
    """Last-resort guard: cut HTML to `limit` without leaving a split tag, a split &entity;
    or an unclosed tag. If tags would be unbalanced after the cut, all markup is dropped."""
    if len(text) <= limit:
        return text
    suffix = "\n…(truncated)"
    cut = text[: max(limit - len(suffix), 0)]
    lt = cut.rfind("<")
    if lt != -1 and ">" not in cut[lt:]:
        cut = cut[:lt]                       # partial tag
    amp = cut.rfind("&")
    if amp != -1 and ";" not in cut[amp:]:
        cut = cut[:amp]                      # partial entity
    opened = re.findall(r"<([a-z]+)[\s>]", cut)
    closed = re.findall(r"</([a-z]+)>", cut)
    if sorted(opened) != sorted(closed):
        cut = _TAG.sub("", cut)              # unbalanced → plain text (entities stay valid)
    return cut + suffix


def _redact(err: object) -> str:
    """httpx errors include the request URL, which contains the bot token."""
    text = str(err)
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    return text.replace(token, "<redacted>") if token else text


def _api_url(method: str) -> str:
    return _API.format(token=os.environ["TELEGRAM_BOT_TOKEN"], method=method)


def _build_caption(
    results: dict, today_str: str, counts: dict | None = None, limit: int = CAPTION_LIMIT
) -> str:
    """Header and cost first; failure lines (plain text capped at FAIL_LINE_MAX, then
    escaped) are dropped whole from the end if the caption would exceed `limit`."""
    ok = results.get("ok", [])
    failed = results.get("failed", [])
    counts = cost_tracker.counts() if counts is None else counts

    lines = [
        f"<b>📸 Stock Photo Pipeline — {html.escape(today_str)}</b>",
        "",
        f"✅ Generated: {len(ok)}",
        f"💰 Cost: {html.escape(_cap(cost_tracker.summary(counts), 130))}",
    ]

    if failed:
        lines.append(f"❌ Failed: {len(failed)}")
        fail_lines = [html.escape(_cap(f"• {f['niche']}: {f['error']}", FAIL_LINE_MAX)) for f in failed]
        used = len("\n".join(lines))
        for i, fl in enumerate(fail_lines):
            rest = len(fail_lines) - i - 1
            tail = len(f"\n  … +{rest} more") if rest else 0
            if used + 1 + len(fl) + tail > limit:
                lines.append(f"  … +{len(fail_lines) - i} more")
                break
            lines.append(fl)
            used += 1 + len(fl)

    return _safe_truncate("\n".join(lines), limit)


def _send_photo(chat_id: str, image_path: Path, caption: str, parse_mode: str | None = "HTML") -> None:
    import httpx

    data = {"chat_id": chat_id, "caption": caption}
    if parse_mode:
        data["parse_mode"] = parse_mode
    with open(image_path, "rb") as f:
        r = httpx.post(
            _api_url("sendPhoto"),
            data=data,
            files={"photo": (image_path.name, f, "image/jpeg")},
            timeout=60,
        )
    r.raise_for_status()


def _send_document(chat_id: str, image_path: Path, caption: str) -> None:
    """Full-resolution original as a file (sendPhoto recompresses and downsizes)."""
    import httpx

    with open(image_path, "rb") as f:
        r = httpx.post(
            _api_url("sendDocument"),
            data={"chat_id": chat_id, "caption": caption},
            files={"document": (image_path.name, f, "image/jpeg")},
            timeout=120,
        )
    r.raise_for_status()


def send_documents(ok_paths: list[str]) -> int:
    """Backup: every finished image as a document, so the chat history keeps the originals after the
    7-day artifact expires. One failure never stops the rest. Returns how many were sent."""
    if not creds_available():
        return 0
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    sent = 0
    for raw in ok_paths:
        path = Path(raw)
        try:
            if not path.exists():
                log.warning(f"Telegram document skipped, file missing: {path.name}")
                continue
            if path.stat().st_size > DOCUMENT_MAX_BYTES:
                log.warning(f"Telegram document skipped, over 49 MB: {path.name}")
                continue
            _send_document(chat_id, path, f"Original: {path.name}")
            sent += 1
        except Exception as e:
            log.error(f"Telegram document failed for {path.name}: {_redact(e)}")
    return sent


def _send_message(chat_id: str, text: str, parse_mode: str | None = "HTML") -> None:
    import httpx

    payload = {"chat_id": chat_id, "text": text}
    if parse_mode:
        payload["parse_mode"] = parse_mode
    r = httpx.post(_api_url("sendMessage"), json=payload, timeout=30)
    r.raise_for_status()


def plan_messages(caption: str, notes: ReviewNotes | None, has_photo: bool) -> list[tuple[str, str]]:
    """[(kind, html_text)] with kind 'photo' or 'message', each within Telegram's limits."""
    if not has_photo:
        room = MESSAGE_LIMIT - len(caption) - 2
        notes_html = notes.format_html(room) if notes and room > 40 else ""
        text = caption + ("\n\n" + notes_html if notes_html else "")
        return [("message", _safe_truncate(text, MESSAGE_LIMIT))]

    full_notes = notes.format_html() if notes else ""
    if len(caption) + 2 + len(full_notes) <= CAPTION_LIMIT:
        return [("photo", caption + ("\n\n" + full_notes if full_notes else ""))]
    out = [("photo", _safe_truncate(caption, CAPTION_LIMIT))]
    if notes:
        out.append(("message", _safe_truncate(notes.format_html(MESSAGE_LIMIT), MESSAGE_LIMIT)))
    return out


def _send(kind: str, chat_id: str, sample: Path | None, text: str) -> None:
    """Send as HTML; if Telegram rejects it (e.g. entity parse error), resend once as plain text."""
    sender = (lambda t, pm: _send_photo(chat_id, sample, t, pm)) if kind == "photo" else (
        lambda t, pm: _send_message(chat_id, t, pm)
    )
    try:
        sender(text, "HTML")
    except Exception as e:
        log.warning(f"Telegram HTML {kind} failed ({_redact(e)}) — resending as plain text")
        sender(to_plain(text), None)


def send_report(
    results: dict, today_str: str, notes: ReviewNotes | None = None
) -> None:
    """Send pipeline summary (+ review notes) to Telegram. Skip gracefully if creds not set."""
    if not creds_available():
        log.warning("TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID not set — skipping Telegram notification")
        return

    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    caption = _build_caption(results, today_str)

    ok_paths = results.get("ok", [])
    sample = Path(ok_paths[0]) if ok_paths else None
    has_photo = bool(sample and sample.exists())

    try:
        for kind, text in plan_messages(caption, notes, has_photo):
            _send(kind, chat_id, sample, text)
        log.info("Telegram notification sent")
    except Exception as e:
        log.error(f"Telegram notification failed: {_redact(e)}")
    if ok_paths:
        n = send_documents(ok_paths)
        log.info(f"Telegram originals sent: {n}/{len(ok_paths)}")
