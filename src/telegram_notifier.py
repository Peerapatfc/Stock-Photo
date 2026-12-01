import html
import logging
import os
from pathlib import Path

from . import cost_tracker
from .review_notes import ReviewNotes

log = logging.getLogger(__name__)

_API = "https://api.telegram.org/bot{token}/{method}"
CAPTION_LIMIT = 1024   # Telegram sendPhoto caption
MESSAGE_LIMIT = 4096   # Telegram sendMessage text


def creds_available() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN")) and bool(os.environ.get("TELEGRAM_CHAT_ID"))


_creds_available = creds_available  # backward-compatible name


def _truncate_html(text: str, limit: int) -> str:
    """Cut escaped HTML text to `limit` chars without splitting an &entity;."""
    if len(text) <= limit:
        return text
    suffix = "\n…(truncated)"
    cut = text[: limit - len(suffix)]
    amp = cut.rfind("&")
    if amp != -1 and ";" not in cut[amp:]:
        cut = cut[:amp]
    return cut + suffix


def _api_url(method: str) -> str:
    return _API.format(token=os.environ["TELEGRAM_BOT_TOKEN"], method=method)


def _build_caption(results: dict, today_str: str, drive_link: str | None, counts: dict | None = None) -> str:
    ok = results.get("ok", [])
    failed = results.get("failed", [])
    counts = cost_tracker.counts() if counts is None else counts
    cost = cost_tracker.total(counts)

    lines = [
        f"<b>📸 Stock Photo Pipeline — {today_str}</b>",
        "",
        f"✅ Generated: {len(ok)}",
        f"💰 Cost: ${cost:.3f} ({html.escape(cost_tracker.breakdown(counts))})",
    ]

    if failed:
        lines.append(f"❌ Failed: {len(failed)}")
        for f in failed:
            lines.append(f"  • {html.escape(str(f['niche']))}: {html.escape(str(f['error'])[:200])}")

    if drive_link:
        lines.append("")
        lines.append(f'📁 <a href="{html.escape(drive_link, quote=True)}">Open in Drive</a>')

    return "\n".join(lines)


def _send_photo(chat_id: str, image_path: Path, caption: str) -> None:
    import httpx

    with open(image_path, "rb") as f:
        r = httpx.post(
            _api_url("sendPhoto"),
            data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
            files={"photo": (image_path.name, f, "image/jpeg")},
            timeout=60,
        )
    r.raise_for_status()


def _send_message(chat_id: str, text: str) -> None:
    import httpx

    r = httpx.post(
        _api_url("sendMessage"),
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=30,
    )
    r.raise_for_status()


def plan_messages(caption: str, notes_html: str, has_photo: bool) -> list[tuple[str, str]]:
    """[(kind, text)] with kind 'photo' or 'message'; keeps each within Telegram's limits."""
    full = caption + ("\n\n" + notes_html if notes_html else "")
    if not has_photo:
        return [("message", _truncate_html(full, MESSAGE_LIMIT))]
    if len(full) <= CAPTION_LIMIT:
        return [("photo", full)]
    out = [("photo", _truncate_html(caption, CAPTION_LIMIT))]
    if notes_html:
        out.append(("message", _truncate_html(notes_html, MESSAGE_LIMIT)))
    return out


def send_report(
    results: dict, today_str: str, drive_link: str | None = None, notes: ReviewNotes | None = None
) -> None:
    """Send pipeline summary (+ review notes) to Telegram. Skip gracefully if creds not set."""
    if not creds_available():
        log.warning("TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID not set — skipping Telegram notification")
        return

    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    caption = _build_caption(results, today_str, drive_link)
    notes_html = notes.format_html() if notes else ""

    ok_paths = results.get("ok", [])
    sample = Path(ok_paths[0]) if ok_paths else None
    has_photo = bool(sample and sample.exists())

    try:
        for kind, text in plan_messages(caption, notes_html, has_photo):
            if kind == "photo":
                _send_photo(chat_id, sample, text)
            else:
                _send_message(chat_id, text)
        log.info("Telegram notification sent")
    except Exception as e:
        log.error(f"Telegram notification failed: {e}")
