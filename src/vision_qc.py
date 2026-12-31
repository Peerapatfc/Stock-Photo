"""Vision QC: ask Gemini whether a FLUX image contains lettering, a signature/watermark or malformed objects.

Pixel QC (qc_checker) can't see FLUX's typical failures. Two semantic passes: check() on the raw
1024x1024 image BEFORE the 16 s upscale, and check_upscaled() on the final JPEG, where upscaler
artifacts (mosaic textures, smeared detail, warped edges) first become visible.

Policy: lettering / signature / watermark -> reject (Adobe rejects these anyway; the image is moved to
rejected/ and the spare prompt covers it). Malformed objects -> review note only (subjective call).
Artifacts in the upscaled image -> reject (Adobe "Quality issues").
Fail-open: no GEMINI_API_KEY, VISION_QC=off, an API error or an unparsable reply never blocks the
pipeline; the image just keeps the usual "needs a human glance" review note.
Uses Gemini only (Groq's model has no vision), up to two free-tier calls per image.
"""
import base64
import io
import json
import logging
import os
import shutil
from pathlib import Path

from PIL import Image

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

ARTIFACT_PROMPT = (
    "You are a strict stock-photo quality inspector. The first image is an AI-generated picture scaled down; "
    "the others are 100% crops of the same picture. Answer ONLY with JSON: "
    '{"artifacts": bool, "detail": str}. artifacts = defects a stock reviewer would refuse: cracked or mosaic '
    "texture on things that should be smooth or granular, painterly or plastic smearing, warped or doubled "
    "edges, melted or malformed objects or food. Natural texture (stone cracks, wood grain, fabric weave) and "
    "soft background blur are NOT artifacts. detail = at most 15 words naming what you saw, or ''."
)

_CROP = 640
_CENTRES = ((0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))


def enabled() -> bool:
    if os.environ.get("VISION_QC", "on").strip().lower() in ("off", "false", "0", "no"):
        return False
    return bool(os.environ.get("GEMINI_API_KEY"))


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _views(image_path: Path) -> list[bytes]:
    """A scaled-down overview plus 100% crops at the centre and the four quadrants."""
    with Image.open(image_path) as src:
        img = src.convert("RGB")
    overview = img.copy()
    overview.thumbnail((1024, 1024))
    views = [_jpeg(overview)]
    for fx, fy in _CENTRES:
        left, top = int(img.width * fx) - _CROP // 2, int(img.height * fy) - _CROP // 2
        views.append(_jpeg(img.crop((left, top, left + _CROP, top + _CROP))))
    return views


def _ask(prompt: str, images: list[bytes]) -> dict:
    content = [{"type": "text", "text": prompt}]
    for data in images:
        b64 = base64.b64encode(data).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    messages = [{"role": "user", "content": content}]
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
        data = _ask(PROMPT, [image_path.read_bytes()])
    except Exception as e:  # noqa: BLE001 — fail-open on anything
        log.warning(f"vision QC skipped ({type(e).__name__}: {str(e)[:120]})")
        last_notes.append(f"vision QC skipped ({type(e).__name__})")
        return True
    detail = str(data.get("detail") or "").strip()[:120]
    if data.get("lettering") is True or data.get("signature_or_watermark") is True:
        kind = "signature/watermark" if data.get("signature_or_watermark") is True else "lettering"
        return _reject(image_path, rejected_dir, kind, detail)
    if data.get("malformed_objects") is True:
        last_notes.append("vision QC: possible malformed objects" + (f" ({detail})" if detail else ""))
    return True


def check_upscaled(image_path: Path, rejected_dir: Path) -> bool:
    """Same contract as check(), for the final JPEG: reject when it has visible artifacts."""
    global last_reason
    last_reason = ""
    last_notes.clear()
    if not enabled():
        return True
    try:
        data = _ask(ARTIFACT_PROMPT, _views(image_path))
    except Exception as e:  # noqa: BLE001 — fail-open on anything
        log.warning(f"vision QC skipped ({type(e).__name__}: {str(e)[:120]})")
        last_notes.append(f"vision QC skipped ({type(e).__name__})")
        return True
    if data.get("artifacts") is True:
        return _reject(image_path, rejected_dir, "artifacts", str(data.get("detail") or "").strip()[:120])
    return True


def _reject(image_path: Path, rejected_dir: Path, kind: str, detail: str) -> bool:
    global last_reason
    last_reason = f"vision QC: {kind}" + (f" ({detail})" if detail else "")
    log.info(f"Vision QC reject {image_path.name}: {last_reason}")
    rejected_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(image_path), str(rejected_dir / image_path.name))
    return False
