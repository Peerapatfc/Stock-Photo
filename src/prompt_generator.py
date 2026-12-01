import json
import logging
import random
import re
from datetime import date, timedelta
from pathlib import Path

import yaml

from . import llm_client, market_insights

last_notes: list[str] = []  # review notes from the most recent generate_prompts() call

BLOCKED_TERMS = [
    # Artist names (copyright in prompt = noncompliance)
    "greg rutkowski", "artgerm", "wlop", "alphonse mucha", "makoto shinkai",
    "kentaro miura",
    # Franchise / brand names
    "disney", "pixar", "marvel", "dc comics", "studio ghibli", "nintendo",
    "pokemon", "ghibli", "star wars", "harry potter", "batman", "superman",
    "spider-man", "iron man", "blade runner", "cyberpunk 2077", "minecraft",
    "lego", "ikea", "apple", "samsung", "coca-cola", "pepsi", "nike", "adidas",
    # Identifiable real-world locations (architecture/landmark IP)
    "eiffel tower", "burj khalifa", "empire state building", "colosseum",
    "big ben", "sydney opera house", "taj mahal", "sagrada familia",
    "chrysler building", "flatiron building", "shard", "louvre",
    "times square", "piccadilly circus",
    # Government agencies
    "nasa", "cia", "fbi", "interpol",
    # AI terms forbidden in Adobe Stock title/keywords
    "generative ai", "ai-generated", "ai generated", "artificial intelligence",
    "machine learning", "stable diffusion", "midjourney", "dall-e", "dalle",
]


def load_niches(config_path: Path) -> list[dict]:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)["niches"]


def load_usage_log(log_path: Path) -> dict:
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_usage_log(log_path: Path, log: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def _is_on_cooldown(niche: dict, log: dict, today: date) -> bool:
    cooldown = niche.get("recent_cooldown_days", 3)
    for i in range(1, cooldown + 1):
        d = (today - timedelta(days=i)).isoformat()
        if niche["name"] in log.get(d, []):
            return True
    return False


def _select_niches(
    niches: list[dict], log: dict, today: date, quota: int, multipliers: dict[str, float] | None = None
) -> list[dict]:
    """Weighted sampling without replacement: niches off cooldown first, then (if the quota needs more)
    niches still on cooldown, then repeats. Never returns fewer than `quota` items when niches exist,
    and a single niche off cooldown no longer fills the whole run (it used to: 3x Retrofuturism)."""
    if not niches:
        return []
    multipliers = multipliers or {}

    def weight(n: dict) -> float:
        return max(float(n.get("weight", 1.0)) * multipliers.get(n["name"], 1.0), 1e-6)

    fresh = [n for n in niches if not _is_on_cooldown(n, log, today)]
    cooling = [n for n in niches if n not in fresh]
    tiers = [t for t in (fresh, cooling) if t]

    selected: list[dict] = []
    while len(selected) < quota:
        for tier in tiers:
            pool = list(tier)
            while pool and len(selected) < quota:
                chosen = random.choices(pool, weights=[weight(n) for n in pool], k=1)[0]
                selected.append(chosen)
                pool.remove(chosen)
        tiers = [list(niches)]  # every niche used once: further picks repeat across all niches
    return selected


def load_subject_log(path: Path) -> dict:
    """niche name -> {base_prompt: ISO date it was last used}."""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _pick_subject(niche: dict, subject_log: dict, today: date) -> str:
    """Least-recently-used base prompt, so a niche never repeats a subject until all others were used."""
    used = subject_log.get(niche["name"], {})
    oldest = min(used.get(p, "") for p in niche["base_prompts"])
    candidates = [p for p in niche["base_prompts"] if used.get(p, "") == oldest]
    choice = random.choice(candidates)
    used[choice] = today.isoformat()
    # drop prompts that were removed from niches.yaml so the log stays bounded
    subject_log[niche["name"]] = {p: d for p, d in used.items() if p in niche["base_prompts"]}
    return choice


# Whole words only: plain substring matching turned "commercial" into "commerl" ("cia") and
# dropped keywords like "pineapple" ("apple").
_BLOCKED_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in BLOCKED_TERMS) + r")\b", re.IGNORECASE)


def _sanitize(text: str) -> str:
    return " ".join(_BLOCKED_RE.sub("", text).split())


def sanitize_metadata(title: str, description: str, keywords: list[str]) -> tuple[str, str, list[str]]:
    clean_kw = [kw for kw in keywords if not _BLOCKED_RE.search(kw)]
    return _sanitize(title), _sanitize(description), clean_kw


PROMPT_SUFFIX = "photorealistic, commercial stock photography, soft diffused natural light, sharp focus, plain unbranded surfaces"

SYSTEM_PROMPT = (
    "You write prompts for FLUX.1 schnell, a text-to-image model with NO negative prompt: anything you "
    "mention may appear, so describe only what should be in the frame and never write 'no X'. "
    "Expand the base prompt into one detailed, commercially viable stock photo prompt of 50-90 words. "
    "SUBJECTS FLUX RENDERS WELL: natural materials, textures, fabrics, paper, wood, stone, food ingredients, "
    "handcrafts, plants, simple tableware, as an empty still life, interior detail or full-frame texture "
    "(keep full-frame textures full-frame). "
    "NEVER INCLUDE (FLUX hallucinates gibberish text and toy-like mechanics): people, faces, hands, "
    "text, letters, numbers, labels, packaging print, signage, logos, books, screens, dials, gauges, "
    "clocks, instruments, machines, gears, electronics, frames, borders. Containers are plain and unlabeled. "
    "Rules: no artist names, no brand names, no real places or landmarks, no franchise or film aesthetics. "
    "AVOID OVERSATURATED STOCK SUBJECTS (Adobe 'similar content' rejection): circuit boards, fiber optics, "
    "neon, glowing particles, CNC, welding, wind turbines, solar panels, sunsets, hands holding seedlings, "
    "leaves on white backgrounds, pellets, lithium cells, Thai looms, lacquerware or ceramics workshops. "
    "EXPOSURE RULES (automated QC rejects clipped highlights, crushed blacks and extreme contrast): evenly lit "
    "mid-tone scene with soft open shadows; light grey, beige, wood, linen or stone surfaces; never pure white "
    "backdrops, fog, glare, black backgrounds, dark rooms, backlight, UV or glowing light. Light is soft and "
    "diffused (overcast daylight or a softbox): never direct sunbeams, bright sun patches, hard window-shaped "
    "shadows or a bright window in the frame — these clip highlights. Neutral accurate "
    "colours, moderate contrast, no HDR or heavy colour grading. "
    "Output only the prompt text, nothing else."
)


def _expand_prompt(base_prompt: str, niche_name: str) -> str:
    completion = llm_client.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Niche: {niche_name}\n"
                    f"Base prompt: {base_prompt}\n\n"
                    "Rewrite as a detailed, commercially differentiated version. Keep the same main subject, "
                    "but change at least two of: composition angle, light direction, colour palette, "
                    "arrangement, or surface. Be specific about materials, weave, grain and texture. "
                    f"End with: {PROMPT_SUFFIX}"
                ),
            },
        ],
        max_tokens=300,
        temperature=0.9,
    )
    if completion.fallback:
        note = f"prompt expansion [{niche_name}] via fallback provider {completion.fallback_note()}"
        logging.getLogger(__name__).warning(note)
        last_notes.append(note)
    return _sanitize(completion.text)


def generate_prompts(
    niches_path: Path,
    log_path: Path,
    quota: int,
    today: date | None = None,
    subject_log_path: Path | None = None,
    persist: bool = True,
) -> list[tuple[str, str]]:
    """persist=False (manual quota-override runs) leaves data/subject_usage_log.json untouched.
    Review notes for this call (fallbacks, base-prompt fallback) are left in `last_notes`."""
    last_notes.clear()
    if today is None:
        today = date.today()
    if subject_log_path is None:
        subject_log_path = log_path.with_name("subject_usage_log.json")
    niches = load_niches(niches_path)
    log = load_usage_log(log_path)
    subject_log = load_subject_log(subject_log_path)
    insights = market_insights.load(log_path.with_name("market_insights.json"))
    # data/*.json may still name niches that were removed from niches.yaml: only current ones count
    multipliers = market_insights.niche_multipliers(insights, today, names={n["name"] for n in niches})
    if multipliers:
        logging.getLogger(__name__).info(
            "Market weights: " + ", ".join(f"{n}={m:.2f}" for n, m in sorted(multipliers.items()))
        )
    selected = _select_niches(niches, log, today, quota, multipliers)

    results = []
    for niche in selected:
        base = _pick_subject(niche, subject_log, today)
        try:
            prompt = _expand_prompt(base, niche["name"])
        except Exception as e:  # LLM down/quota: an unexpanded prompt beats losing the run
            logging.getLogger(__name__).error(f"Prompt expansion failed ({e}) — using base prompt")
            last_notes.append(
                f"prompt expansion [{niche['name']}] failed ({type(e).__name__}) — used unexpanded base prompt"
            )
            prompt = _sanitize(f"{base}, {PROMPT_SUFFIX}")
        results.append((prompt, niche["name"]))

    if persist:
        save_usage_log(subject_log_path, subject_log)
    return results


def update_usage_log(log_path: Path, used_niches: list[str], today: date | None = None) -> None:
    if today is None:
        today = date.today()
    log = load_usage_log(log_path)
    log[today.isoformat()] = used_niches
    cutoff = (today - timedelta(days=30)).isoformat()
    log = {k: v for k, v in log.items() if k >= cutoff}
    save_usage_log(log_path, log)
