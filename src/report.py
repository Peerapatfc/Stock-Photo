import logging
from datetime import date
from pathlib import Path

from . import cost_tracker
from .review_notes import ReviewNotes

log = logging.getLogger(__name__)


def build_text(results: dict, today: str, notes: ReviewNotes | None = None, counts: dict | None = None) -> str:
    ok = results.get("ok", [])
    failed = results.get("failed", [])
    counts = cost_tracker.counts() if counts is None else counts

    lines = [
        f"\n[{today}] Pipeline complete",
        f"  Succeeded : {len(ok)}",
        f"  Failed    : {len(failed)}",
        f"  Cost      : ${cost_tracker.total(counts):.3f} ({cost_tracker.breakdown(counts)})",
    ]

    for f in failed:
        lines.append(f"  FAIL [{f['niche']}]: {f['error']}")

    if notes:
        lines.append(notes.format_text())

    return "\n".join(lines)


def write(results: dict, log_path: Path, notes: ReviewNotes | None = None) -> None:
    text = build_text(results, date.today().isoformat(), notes)
    print(text)
    log.info(text)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")
