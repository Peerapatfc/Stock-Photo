"""Per-run review notes: why images failed, what was skipped, which fallbacks ran.

Collected by pipeline.py, printed by report.py and appended to the Telegram report.
"""
import html


class ReviewNotes:
    def __init__(self) -> None:
        self.run: list[str] = []
        self.images: dict[str, list[str]] = {}

    def add_run(self, note: str) -> None:
        if note not in self.run:
            self.run.append(note)

    def add(self, label: str, note: str) -> None:
        self.images.setdefault(label, []).append(note)

    def __bool__(self) -> bool:
        return bool(self.run or self.images)

    def lines(self) -> list[str]:
        out = [f"- {n}" for n in self.run]
        for label, notes in self.images.items():
            out.append(f"- [{label}] " + "; ".join(notes))
        return out

    def format_text(self) -> str:
        if not self:
            return ""
        return "Review notes:\n" + "\n".join(f"  {l}" for l in self.lines())

    def format_html(self) -> str:
        """Telegram HTML parse_mode: every note is escaped (QC reasons contain '>' and '<')."""
        if not self:
            return ""
        return "<b>Review notes</b>\n" + "\n".join(html.escape(l) for l in self.lines())
