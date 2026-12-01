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
            return "Review notes: none"
        return "Review notes:\n" + "\n".join(f"  {l}" for l in self.lines())

    def format_html(self, limit: int | None = None) -> str:
        """Telegram HTML parse_mode. Notes are cut on *plain text* and then escaped, and whole
        lines are dropped to fit `limit`, so markup and &entities; can never be split."""
        if not self:
            return ""
        header = "<b>Review notes</b>"
        body = [html.escape(_cap(l, LINE_MAX)) for l in self.lines()]
        if limit is None:
            return "\n".join([header, *body])
        out, used = [header], len(header)
        for i, line in enumerate(body):
            remaining = len(body) - i - 1
            more = f"\n… +{remaining} more (see pipeline.log)" if remaining else ""
            if used + 1 + len(line) + len(more) > limit:
                out.append(f"… +{len(body) - i} more (see pipeline.log)")
                break
            out.append(line)
            used += 1 + len(line)
        text = "\n".join(out)
        return text if len(text) <= limit else ""


LINE_MAX = 300


def _cap(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"
