import json
import logging
import subprocess
from pathlib import Path

from . import llm_client, market_insights
from .prompt_generator import sanitize_metadata

log = logging.getLogger(__name__)

TARGET_KEYWORDS = 30
MIN_KEYWORDS = 25      # retry below this (Adobe accepts 5-49; 25+ keeps the long tail)
TITLE_IDEAL_MAX = 70


def _parse_json(text: str) -> dict:
    """json.loads, tolerating a ```json fence some providers add despite JSON mode."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("metadata JSON is not an object")
    return data


def _generate_metadata(prompt: str, niche: str, hints: list[str] | None = None, info: dict | None = None) -> dict:
    hint_line = (
        f"Buyer vocabulary seen in top-ranked listings for this niche (use only the ones that truly "
        f"describe the image): {', '.join(hints)}.\n"
        if hints
        else ""
    )
    info = {} if info is None else info
    meta: dict = {}
    for attempt in range(3):
        completion = llm_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an Adobe Stock metadata specialist. "
                        "Generate SEO-optimized English metadata for commercial stock photos. "
                        "CRITICAL IP RULES — never use these in title, description, or keywords: "
                        "brand names, franchise names, film/TV/game titles, character names, "
                        "trademarked aesthetic terms (e.g. 'cyberpunk', 'steampunk' as brand), "
                        "any term that implies a specific copyrighted work or style. "
                        "Use only generic descriptive terms. "
                        "Output valid JSON only, no markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Niche: {niche}\n"
                        f"Image description: {prompt}\n"
                        f"{hint_line}\n"
                        "Return JSON with:\n"
                        '- "title": ideally under 70 characters (hard max 200), plain descriptive English. '
                        "Lead with the single most visually important subject, then one or two qualifiers "
                        "(material, setting). No gear jargon, no filler like 'high quality'. "
                        "Do NOT include: 'generative AI', 'AI-generated', "
                        "'artificial intelligence', 'AI', 'machine learning', or any AI-related terms.\n"
                        '- "description": 1-2 sentences describing commercial use cases\n'
                        '- "keywords": array of EXACTLY 30 English keywords, no duplicates, ordered from most '
                        "to least relevant (Adobe weights the first 10 most). The first 10 must be the subject "
                        "words buyers would actually type (concrete nouns first, e.g. the object, its material, "
                        "the setting), then use-case concepts. Remaining 20 expand to related concepts and synonyms. "
                        "Do NOT include 'generative AI', 'AI-generated', 'artificial intelligence', or any AI-related terms in keywords. "
                        "Must include at least 30 items."
                    ),
                },
            ],
            max_tokens=700,
            temperature=0.3,
            json_mode=True,
        )
        info["provider"] = completion.provider
        info["fallback"] = completion.fallback
        info["fallback_note"] = completion.fallback_note()
        info["attempts"] = attempt + 1
        try:
            candidate = _parse_json(completion.text)
        except ValueError as e:  # json.JSONDecodeError is a ValueError
            log.warning(f"Metadata retry {attempt + 1}/3 — invalid JSON from {completion.provider}: {e}")
            continue
        meta = candidate
        kw_count = len(meta.get("keywords", []))
        if kw_count >= MIN_KEYWORDS:
            return meta  # Adobe: 5-49 keywords accepted; 25+ keeps the long tail without padding
        log.warning(f"Metadata retry {attempt + 1}/3 — only {kw_count} keywords generated")
    if not meta:
        raise ValueError("metadata generation returned no valid JSON after 3 attempts")
    log.error(f"Failed to generate {MIN_KEYWORDS}+ keywords after 3 attempts, using last result")
    return meta


def review(info: dict) -> list[str]:
    """Human-readable review notes for one image's metadata step."""
    notes = []
    if info.get("fallback"):
        notes.append(f"metadata via fallback provider {info.get('fallback_note') or info.get('provider')}")
    kw = info.get("keywords")
    if kw is not None and kw < TARGET_KEYWORDS:
        notes.append(f"keywords {kw}/{TARGET_KEYWORDS} (after {info.get('attempts', '?')} attempts)")
    if info.get("title_len", 0) > TITLE_IDEAL_MAX:
        notes.append(f"title {info['title_len']} chars (> {TITLE_IDEAL_MAX})")
    exif = info.get("exiftool")
    if exif == "missing":
        notes.append("exiftool not found — metadata NOT embedded")
    elif exif == "failed":
        notes.append("exiftool write failed — metadata NOT embedded")
    elif exif == "basic":
        notes.append("exiftool full IPTC failed, basic fields only")
    return notes


def write(
    image_path: Path, prompt: str, niche: str, contributor_name: str, insights_path: Path | None = None
) -> dict:
    """Generate + embed metadata. Returns info for review notes (provider, keywords, exiftool status)."""
    if insights_path is None:
        insights_path = Path(__file__).parent.parent / "data" / "market_insights.json"
    hints = market_insights.keyword_hints(market_insights.load(insights_path), niche)
    info: dict = {}
    meta = _generate_metadata(prompt, niche, hints, info)
    title, description, kw_list = sanitize_metadata(
        str(meta.get("title", niche))[:200],
        str(meta.get("description", "")),
        [str(k) for k in meta.get("keywords", [])][:50],
    )
    info["keywords"] = len(kw_list)
    info["title_len"] = len(title)
    log.info(f"Keywords generated: {len(kw_list)} (provider={info.get('provider')})")
    success = _run_exiftool_full(image_path, title, description, kw_list, prompt, contributor_name)
    if success is None:
        info["exiftool"] = "missing"
    elif success:
        info["exiftool"] = "full"
    else:
        log.warning(f"Full IPTC write failed for {image_path.name}, falling back to basic fields")
        ok = _run_exiftool_basic(image_path, title, description, kw_list, contributor_name)
        info["exiftool"] = "basic" if ok else "failed"
    return info


def _run_exiftool_full(
    image_path: Path,
    title: str,
    description: str,
    keywords: list,
    prompt: str,
    contributor_name: str,
) -> bool | None:
    """True = written, False = exiftool error, None = exiftool not installed."""
    cmd = [
        "exiftool",
        f"-IPTC:ObjectName={title}",
        f"-Title={title}",
        f"-Description={description}",
        f"-IPTC:Caption-Abstract={description}",
        *[f"-Keywords={kw}" for kw in keywords],
        "-XMP-iptcExt:DigitalSourceType=trainedAlgorithmicMedia",
        "-XMP-plus:ModelStatus=NotAModel",
        f"-IPTC:By-line={contributor_name}",
        "-XMP-iptcExt:AISystemUsed=Black Forest Labs FLUX.1 [schnell] via Cloudflare Workers AI",
        "-XMP-iptcExt:AISystemVersionUsed=flux-1-schnell",
        f"-XMP-iptcExt:AIPromptInformation={prompt[:1000]}",
        f"-XMP-iptcExt:AIPromptWriterName={contributor_name}",
        "-overwrite_original",
        str(image_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        log.warning("exiftool not found — metadata skipped (install exiftool and add to PATH)")
        return None
    if result.returncode == 0:
        log.info(f"Metadata written (full IPTC 2025.1): {image_path.name}")
        return True
    log.debug(f"exiftool stderr: {result.stderr.strip()}")
    return False


def _run_exiftool_basic(
    image_path: Path,
    title: str,
    description: str,
    keywords: list,
    contributor_name: str,
) -> bool:
    cmd = [
        "exiftool",
        f"-IPTC:ObjectName={title}",
        f"-Title={title}",
        f"-Description={description}",
        f"-IPTC:Caption-Abstract={description}",
        *[f"-Keywords={kw}" for kw in keywords],
        "-XMP-iptcExt:DigitalSourceType=trainedAlgorithmicMedia",
        f"-IPTC:By-line={contributor_name}",
        "-overwrite_original",
        str(image_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        log.warning("exiftool not found — metadata skipped")
        return False
    if result.returncode == 0:
        log.info(f"Metadata written (basic fallback): {image_path.name}")
        return True
    log.error(f"exiftool basic fallback failed: {result.stderr.strip()}")
    return False
