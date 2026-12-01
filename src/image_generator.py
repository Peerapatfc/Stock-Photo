"""Image generation via Cloudflare Workers AI FLUX.1 [schnell] (free tier: 10k neurons/day).

POST https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell
JSON {prompt, steps} -> {"result": {"image": "<base64 JPEG>"}, "success": true}

Measured: output is always 1024x1024 (width/height are rejected with 400 code 5006),
~3-5 s per call. Neuron cost per image: see cost_tracker.NEURONS_PER_IMAGE. No negative prompt.

Retries (tenacity): transient 429, 5xx and connection/timeout errors.
Cloudflare error 4006 ("you have used up your daily free allocation of 10,000 neurons") also
comes back as HTTP 429 but is NOT retried: QuotaExhausted is raised at once and the pipeline
stops generating (the allocation resets 00:00 UTC).
HTTP 400 with error code 8007 (NSFW filter, usually a false positive on harmless prompts) is
retried once with a softened prompt, then raised; the pipeline moves on to the next prompt.
"""
import base64
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from . import cost_tracker

log = logging.getLogger(__name__)

MODEL = "@cf/black-forest-labs/flux-1-schnell"
STEPS = 8            # max for flux-1-schnell
SIZE = (1024, 1024)  # fixed by the model
MAX_PROMPT_CHARS = 2048
NSFW_CODE = 8007
QUOTA_CODE = 4006  # daily free neuron allocation used up
TIMEOUT = 120.0


class ImageGenError(RuntimeError):
    """Non-retryable generation failure (bad request, NSFW filter twice, malformed response)."""


class NSFWFiltered(ImageGenError):
    pass


class QuotaExhausted(ImageGenError):
    """Cloudflare daily free neuron allocation used up (code 4006). Not retried."""


class _Retryable(RuntimeError):
    """429 / 5xx — retried by tenacity."""


def creds_available() -> bool:
    return bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"))


def _url() -> str:
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    return f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}"


def _error_codes(resp: httpx.Response) -> list[int]:
    try:
        errors = resp.json().get("errors") or []
    except (ValueError, AttributeError):
        return []
    return [e.get("code") for e in errors if isinstance(e, dict)]


def _is_daily_quota(resp: httpx.Response) -> bool:
    return QUOTA_CODE in _error_codes(resp) or "daily free allocation" in resp.text.lower()


_SOFTEN_DROP = re.compile(
    r"\b(skin|bare|naked|nude|flesh|body|bodies|blood|bloody|wound|sensual|intimate|bed|bedroom|"
    r"lingerie|massage|young|girl|boy|child|children|kid|kids)\b",
    re.IGNORECASE,
)


def soften_prompt(prompt: str) -> str:
    """Strip words that commonly trip the NSFW classifier and frame the prompt as a product still life."""
    text = " ".join(_SOFTEN_DROP.sub("", prompt).split())
    return f"Wholesome still life product photograph, family friendly, no people. {text}"[:MAX_PROMPT_CHARS]


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (_Retryable, httpx.TransportError))


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential(min=4, max=30),
    reraise=True,
)
def _call(prompt: str) -> bytes:
    headers = {"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"}
    resp = httpx.post(_url(), headers=headers, json={"prompt": prompt[:MAX_PROMPT_CHARS], "steps": STEPS},
                      timeout=TIMEOUT)
    if resp.status_code == 429 and _is_daily_quota(resp):
        raise QuotaExhausted("Cloudflare daily free neuron allocation exhausted (code 4006, resets 00:00 UTC)")
    if resp.status_code == 429 or resp.status_code >= 500:
        log.warning(f"FLUX HTTP {resp.status_code}, retrying")
        raise _Retryable(f"HTTP {resp.status_code}")
    if resp.status_code != 200:
        codes = _error_codes(resp)
        if NSFW_CODE in codes:
            raise NSFWFiltered(f"HTTP {resp.status_code} code {NSFW_CODE} (NSFW filter)")
        raise ImageGenError(f"HTTP {resp.status_code} codes {codes}")
    try:
        img = base64.b64decode(resp.json()["result"]["image"])
    except (ValueError, KeyError, TypeError) as e:
        raise ImageGenError(f"malformed FLUX response ({type(e).__name__})") from e
    # Every successful call uses free-tier neurons, even if QC rejects the image later.
    cost_tracker.record("cloudflare-flux")
    return img


def generate_image(prompt: str) -> bytes:
    """Returns JPEG bytes (1024x1024)."""
    if not creds_available():
        raise ImageGenError("CLOUDFLARE_ACCOUNT_ID/CLOUDFLARE_API_TOKEN not set")
    log.info("Generating image via Cloudflare FLUX.1 schnell...")
    try:
        return _call(prompt)
    except NSFWFiltered:
        log.warning("FLUX NSFW filter (8007) — retrying once with a softened prompt")
        return _call(soften_prompt(prompt))


def save_generated(img_bytes: bytes, prompt: str, niche: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    slug = re.sub(r"[^\w]", "_", niche.lower())[:20]
    img_path = output_dir / f"{ts}_{slug}.jpg"  # FLUX returns JPEG; keep the original bytes
    img_path.write_bytes(img_bytes)

    sidecar = img_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "niche": niche,
                "model": MODEL,
                "size": f"{SIZE[0]}x{SIZE[1]}",
                "steps": STEPS,
                "generated_at": datetime.now().isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info(f"Saved: {img_path.name} ({len(img_bytes) // 1024}KB)")
    return img_path
