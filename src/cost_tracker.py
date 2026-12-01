"""Counts every paid API call actually made during a run, so reports show real spend.

Call `record()` right after a paid request succeeds (failed requests are not billed).
gpt-image-2 images are counted even if QC later rejects them; Groq/Gemini are free
tiers and are recorded at $0 only so the report shows which provider was used.
"""
from collections import Counter

# USD per call. Estimates carried over from the previous fixed-cost report.
PRICES = {
    "gpt-image-2": 0.041,        # 1536x1024 image
    "replicate-esrgan": 0.003,   # Replicate Real-ESRGAN run
    "openai-chat": 0.001,        # gpt-4o-mini prompt/metadata call (rollback path only)
    "groq-chat": 0.0,            # free tier
    "gemini-chat": 0.0,          # free tier
}

_counts: Counter = Counter()


def reset() -> None:
    _counts.clear()


def record(item: str, n: int = 1) -> None:
    if item not in PRICES:
        raise KeyError(f"unknown cost item: {item}")
    _counts[item] += n


def counts() -> dict[str, int]:
    return dict(_counts)


def total(counts_: dict[str, int] | None = None) -> float:
    c = _counts if counts_ is None else counts_
    return sum(PRICES[k] * n for k, n in c.items())


def breakdown(counts_: dict[str, int] | None = None) -> str:
    """One line, paid items only, e.g. 'gpt-image-2 x4 $0.164, replicate-esrgan x1 $0.003'."""
    c = _counts if counts_ is None else counts_
    parts = [f"{k} x{n} ${PRICES[k] * n:.3f}" for k, n in sorted(c.items()) if n and PRICES[k] > 0]
    return ", ".join(parts) or "no paid calls"
