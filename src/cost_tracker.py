"""Free-tier usage for one run. Every service is free now, so cost is always $0.00; what matters
is how close a run gets to the free limits.

- cloudflare-flux : one successful FLUX image (QC-rejected images count too). Estimated
                    NEURONS_PER_IMAGE neurons each vs the CLOUDFLARE_DAILY_NEURONS free quota.
                    The FLUX response does not report neurons used, so this is an estimate.
- groq-chat / gemini-chat : LLM calls (prompt expansion + metadata), free tiers.
- upscale seconds : local CPU Real-ESRGAN time (GitHub Actions minutes).
"""
from collections import Counter

ITEMS = ("cloudflare-flux", "groq-chat", "gemini-chat")
# ESTIMATE per call (the API response has no usage field). Measured once on the Cloudflare
# dashboard (2026-12-02, one flux-1-schnell call, steps=8, 1024x1024): 326.4 neurons.
NEURONS_PER_IMAGE = 330
CLOUDFLARE_DAILY_NEURONS = 10_000

_counts: Counter = Counter()
_upscale_seconds = 0.0


def reset() -> None:
    global _upscale_seconds
    _counts.clear()
    _upscale_seconds = 0.0


def record(item: str, n: int = 1) -> None:
    if item not in ITEMS:
        raise KeyError(f"unknown usage item: {item}")
    _counts[item] += n


def record_upscale(seconds: float) -> None:
    global _upscale_seconds
    _upscale_seconds += seconds


def counts() -> dict[str, int]:
    c = dict(_counts)
    if _upscale_seconds:
        c["upscale-seconds"] = round(_upscale_seconds)
    return c


def neurons(counts_: dict[str, int] | None = None) -> int:
    c = counts() if counts_ is None else counts_
    return c.get("cloudflare-flux", 0) * NEURONS_PER_IMAGE


def breakdown(counts_: dict[str, int] | None = None) -> str:
    """One line, e.g. 'FLUX x4 ~1320/10000 neurons est. (13.2%), groq x6, upscale 310s'."""
    c = counts() if counts_ is None else counts_
    n = neurons(c)
    parts = [f"FLUX x{c.get('cloudflare-flux', 0)} ~{n}/{CLOUDFLARE_DAILY_NEURONS} neurons est. "
             f"({n / CLOUDFLARE_DAILY_NEURONS:.1%})"]
    for item, label in (("groq-chat", "groq"), ("gemini-chat", "gemini")):
        if c.get(item):
            parts.append(f"{label} x{c[item]}")
    if c.get("upscale-seconds"):
        parts.append(f"upscale {c['upscale-seconds']}s")
    return ", ".join(parts)


def summary(counts_: dict[str, int] | None = None) -> str:
    """'$0.00 (FLUX x4 ~1320/10000 neurons est. (13.2%), ...)' — used by report.py and Telegram."""
    return f"$0.00 ({breakdown(counts_)})"
