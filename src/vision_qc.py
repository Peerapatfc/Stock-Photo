"""Vision QC: ask Gemini whether a FLUX image contains lettering, a signature/watermark or malformed objects.

Pixel QC (qc_checker) can't see FLUX's typical failures. This is a second, semantic pass on the raw
1024x1024 image, run BEFORE the 16 s upscale.

Policy: lettering / signature / watermark -> reject (Adobe rejects these anyway; the image is moved to
rejected/ and the spare prompt covers it). Malformed objects -> review note only (subjective call).
Fail-open: no GEMINI_API_KEY, VISION_QC=off, an API error or an unparsable reply never blocks the
pipeline; the image just keeps the usual "needs a human glance" review note.
Uses Gemini only (Groq's model has no vision), one free-tier call per image.
"""
import base64
import json
import logging
import os
import shutil
from pathlib import Path

from . import llm_client

log = logging.getLogger(__name__)

last_reason = ""
last_notes: list[str] = []

PROMPT = (
    "You are a strict stock-photo quality inspector. Look at this AI-generated image and answer ONLY "
    'with JSON: {"lettering": bool, "signature_or_watermark": bool, "malformed_objects": bool, "detail": str}. '
    "lettering = any readable or pseudo-readable letters, numbers or logos (fabric weave, brush strokes "
    "and abstract patterns are NOT lettering). signature_or_watermark = an artist signature, stamp or "
    "watermark, usually in a corner. malformed_objects = hands, tools or objects with impossible geometry, "
    "melted or fused parts, or a toy-like look. detail = at most 15 words naming what you saw, or ''."
)


def enabled() -> bool:
    if os.environ.get("VISION_QC", "on").strip().lower() in ("off", "false", "0", "no"):
        return False
    return bool(os.environ.get("GEMINI_API_KEY"))


def _ask(image_path: Path) -> dict:
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]
    reply = llm_client.chat(messages, max_tokens=300, temperature=0.0, json_mode=True, providers=["gemini"])
    data = json.loads(reply.text)
    if not isinstance(data, dict):
        raise ValueError("vision reply is not a JSON object")
    return data


def check(image_path: Path, rejected_dir: Path) -> bool:
    """True = keep going. Sets last_reason when rejecting and last_notes for the review notes."""
    global last_reason
    last_reason = ""
    last_notes.clear()
    if not enabled():
        return True
    try:
        data = _ask(image_path)
    except Exception as e:  # noqa: BLE001 — fail-open on anything
        log.warning(f"vision QC skipped ({type(e).__name__}: {str(e)[:120]})")
        last_notes.append(f"vision QC skipped ({type(e).__name__})")
        return True
    detail = str(data.get("detail") or "").strip()[:120]
    if data.get("lettering") is True or data.get("signature_or_watermark") is True:
        kind = "signature/watermark" if data.get("signature_or_watermark") is True else "lettering"
        last_reason = f"vision QC: {kind}" + (f" ({detail})" if detail else "")
        log.info(f"Vision QC reject {image_path.name}: {last_reason}")
        rejected_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(image_path), str(rejected_dir / image_path.name))
        return False
    if data.get("malformed_objects") is True:
        last_notes.append("vision QC: possible malformed objects" + (f" ({detail})" if detail else ""))
    return True
