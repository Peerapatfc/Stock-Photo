# CLAUDE.md — Stock Photo Pipeline

## Project Goal

Pipeline (Mon/Wed/Fri): Cloudflare Workers AI FLUX.1 schnell → local Real-ESRGAN general-x4v3 upscale (CPU) → IPTC metadata (Groq → Gemini) → Adobe Stock SFTP upload → Telegram notification.
Backup of finished images = the GitHub Actions artifact (`output/*/ready/`, 7-day retention) + every finished image sent as a full-resolution Telegram *document* (kept in the chat; the photo preview is recompressed) + the Telegram preview. There is no Google Drive backup (removed).
Target: 3 images/run at **$0/month** — every service is a free tier; sell on Adobe Stock at 33% royalty.
**Never add a paid API** (OpenAI, Replicate, ...). The `openai` Python package stays only as the HTTP client for Groq's/Gemini's OpenAI-compatible endpoints.

## Key Constraints

- **FLUX (`src/image_generator.py`)** — `POST .../accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell` with `{prompt, steps: 8}`; `result.image` is a base64 JPEG. Output is **always 1024x1024**: `width`/`height` are rejected (400 code 5006). ~3-5 s/call. The response has no usage field; `cost_tracker.NEURONS_PER_IMAGE = 330` is an estimate from one dashboard reading (2026-12-02, one call = 326.4 neurons; the dashboard's "used today" counter lags/stays 0, use the "Last 24 hours" chart). The earlier account hit 4006 sooner than 10k/day suggests; its real reset time is unverified.
- **No negative prompt** — FLUX draws whatever is mentioned, so prompts describe only what is in frame (no "no people / no text" phrases in base prompts; the LLM system prompt carries the exclusions).
- **Daily quota exhausted** — HTTP 429 with error code 4006 ("daily free allocation") raises `QuotaExhausted`: no retries, the pipeline stops generating at once and adds the review note "Cloudflare daily free neuron quota exhausted (resets 00:00 UTC)". A plain/transient 429 still gets the tenacity backoff.
- **0 images ⇒ red run** — after report + Telegram are sent, `run_pipeline` raises `SystemExit` when nothing was produced; the usage log is not updated and the workflow's commit step (`success() && !inputs.quota`) is skipped.
- **NSFW false positives** — HTTP 400 code 8007 is retried once with `soften_prompt()`, then raised; the pipeline's spare prompt covers the loss. 429/5xx/connection errors retry with tenacity (4 attempts).
- **Text-free subjects only** — FLUX hallucinates gibberish text and toy-like mechanics on equipment, instruments, dials, gauges, labels, packaging, screens and signage. Niches stick to materials, textures, textiles, food ingredients, handcrafts. Each run adds a review note that FLUX output needs a human glance for text/signature artifacts or malformed objects (pixel QC can't see them).
- **Real-ESRGAN, never a Pillow upscale** — Adobe rejects LANCZOS upscaling. Local `realesr-general-x4v3` (SRVGGNetCompact, plain CPU torch) does 1024² → 4096², then the JPEG is LANCZOS-*downscaled* to `upscale_long_side` (settings.yaml, 2560 = 6.6 MP; Adobe minimum 4 MP) because the raw x4 output looks painterly at 100%. `REALESRGAN_WEIGHTS` is required — there is no other backend. ~15-19 s/image on a Mac.
- **Vision QC (`src/vision_qc.py`)** — after pixel QC and before the upscale, Gemini (image input, JSON) is asked about lettering / signature / watermark / malformed objects on the raw 1024² image. Lettering, signature or watermark ⇒ reject (file moved to `rejected/`, spare prompt covers it); malformed objects ⇒ review note only. **Fail-open**: no `GEMINI_API_KEY`, `VISION_QC=off`, an API error or an unparsable reply never blocks the run (adds a "vision QC skipped" note). Gemini only (Groq has no vision); `llm_client.chat(providers=["gemini"])`. The vision-capable default model is unverified live.
- **Upscaled-image QC (`vision_qc.check_upscaled`)** — after `check_post_upscale`, Gemini gets a downscaled overview plus five 640 px 100% crops of the final JPEG; visible artifacts ⇒ reject. Same fail-open and `VISION_QC=off` rules; one extra call per image.
- **Saturation guard, not a looser QC** — `upscaler.reduce_saturation` scales HSV-S only when the output would fail `check_post_upscale`. Don't raise `MAX_HIGH_SAT_FRACTION` instead.
- **QC** — `check_post_upscale` measures sharpness after normalizing to ~1 MP keeping the aspect ratio. Most FLUX QC failures are overexposure from sunbeams/bright windows: prompts ask for soft diffused/overcast light.
- **LLM text calls go through `src/llm_client.py`** — Groq `openai/gpt-oss-120b` → Gemini (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`, unverified). Falls back on any API error except a plain 400; fallbacks show up in review notes. If expansion fails entirely, the base prompt + `PROMPT_SUFFIX` is used.
- **Blocked terms match whole words** (`prompt_generator._BLOCKED_RE`) — substring matching used to turn "commercial" into "commerl".
- **Token check** (`run_daily.py` → `token_checker`) stops the run early with a clear message when `CLOUDFLARE_ACCOUNT_ID`/`CLOUDFLARE_API_TOKEN`, an LLM key or the weights file is missing; `pipeline.run_pipeline` also refuses to start without Cloudflare creds. Checks are presence-only (no quota spent).
- **Usage, not cost** — `cost_tracker` counts FLUX images (incl. QC-rejected) → neurons, Groq/Gemini calls, upscale seconds; report/Telegram show `Cost: $0.00 (FLUX x4 ~1320/10000 neurons est. ...)`. Empty review notes print `Review notes: none`.
- **Manual runs never touch rotation state** — `DAILY_QUOTA_OVERRIDE` (capped at `daily_quota`) ⇒ no write to `data/niche_usage_log.json` / `subject_usage_log.json` and no commit; `SKIP_SFTP_UPLOAD=true` skips Adobe upload.
- **Graceful skips** — exiftool missing ⇒ log warning, metadata not embedded; SFTP creds missing ⇒ no upload; `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` both needed (sends photo of first successful image, then each ready image as a document via `send_documents`; a failed or >49 MB file is skipped and logged). R2 was rejected as a backup: it needs a payment method on file. None of these stop the pipeline.
- **Niche slugs use `re.sub(r"[^\w]", "_", name)`** — keeps file names safe.
- **Tests**: `pip install -r requirements-dev.txt && python -m pytest -q` — fully mocked, no network/torch.

## Architecture

```
run_daily.py (token_checker) → pipeline.py (error-isolated per image)
  prompt_generator → image_generator (FLUX) → qc_checker → vision_qc → upscaler → qc_checker.check_post_upscale → vision_qc.check_upscaled
  → metadata_writer → adobe_stock_uploader → report → telegram_notifier
  shared: llm_client (prompt_generator, metadata_writer), cost_tracker, review_notes
```

Each image wrapped in try/except — one failure doesn't stop the batch. `daily_quota + spare_buffer` prompts are generated; the loop stops at `daily_quota` successes.

## Config Files

- `config/settings.yaml` — `daily_quota`, `spare_buffer`, `contributor_name`, `upscale_long_side`
- `config/niches.yaml` — 3 niches: **Abstract Color Texture** (9 prompts), **Authentic Cultural Scenes** (8), **Sustainable Sophistication** (7). Every base prompt was generated once with FLUX and kept only if it passed QC with no text artifacts, watermark, frame or plastic/malformed look. Technical/Industrial Trades, Scientific Research Equipment and Retrofuturism were removed (FLUX text/mechanics failures).
- Base prompts must be mid-tone and soft-diffused lit (no sunbeams / bright windows in frame, no black or pure-white backdrops) and must not reuse subjects Adobe already rejected as similar (PCBs, fiber optics, CNC, welding, pellets, lithium cells, Thai loom/lacquerware/ceramics, wind turbines).
- `data/niche_usage_log.json` — niches used per date, committed by GitHub Actions. May still contain removed niche names; code ignores them.
- `data/subject_usage_log.json` — last-used date per base prompt; `prompt_generator` picks the least-recently-used subject per niche. Also committed by GitHub Actions.
- `data/market_insights.json` — Adobe Stock search proxies (method: `docs/market_research_th.md`). `market_insights.niche_multipliers(..., names=current niches)` → weight multipliers 0.6–1.5 (ignored if >60 days old); `keyword_hints` feed `metadata_writer`. Refreshed weekly by the `adobe-stock-market-research` scheduled task, which commits only this file; `market_terms` in `niches.yaml` lists what it measures.
- Metadata follows Adobe's guidance: title ideally < 70 chars, 30 keywords with the 10 most buyer-relevant first.

## Environment Variables

```
CLOUDFLARE_ACCOUNT_ID     — Workers AI account (FLUX image generation, required)
CLOUDFLARE_API_TOKEN      — token with Workers AI permission (required)
GROQ_API_KEY              — prompt expansion + metadata (default provider)
GEMINI_API_KEY            — LLM fallback; GEMINI_MODEL overrides the (unverified) default model id
METADATA_PROVIDER         — groq (default) | gemini
GROQ_FALLBACK             — auto: groq→gemini (default) | gemini: gemini only | none: groq only
REALESRGAN_WEIGHTS        — path to realesr-general-x4v3.pth (required; set by the workflow)
SKIP_SFTP_UPLOAD          — true = skip Adobe upload (workflow_dispatch input `skip_upload`, default true)
DAILY_QUOTA_OVERRIDE      — overrides daily_quota (workflow_dispatch input `quota`)
ADOBE_STOCK_SFTP_USER     — contributor SFTP username (optional)
ADOBE_STOCK_SFTP_PASS     — contributor SFTP password (optional)
TELEGRAM_BOT_TOKEN        — Telegram bot (optional)
TELEGRAM_CHAT_ID          — chat/channel to notify (optional)
```

## Niche Rotation Logic

`prompt_generator._select_niches`: weighted sampling without replacement — niches off cooldown (`recent_cooldown_days`) first, then niches still on cooldown, then repeats across all niches. With 3 niches and `daily_quota + spare_buffer = 4`, a run always gets 4 prompts covering all 3 niches (never empty, never 4x the only fresh niche). Weights are multiplied by market multipliers for current niches only. Selection is saved to `data/niche_usage_log.json` (scheduled runs only).

## Metadata Standard

IPTC 2025.1 via exiftool ≥ 13.40 (`XMP-iptcExt` namespace). Falls back to basic fields if full write fails.
Required Adobe Stock fields: `Title`, `Description`, `Keywords`, `DigitalSourceType=trainedAlgorithmicMedia`, `By-line`. `AISystemUsed` = FLUX.1 [schnell] via Cloudflare Workers AI.

## GitHub Actions

- Cron: `0 1 * * 1,3,5` (Mon/Wed/Fri 08:00 ICT); `timeout-minutes: 60`
- Installs exiftool via `apt-get install -y libimage-exiftool-perl`
- Installs CPU-only torch (PyTorch CPU index, not in requirements.txt) and realesr-general-x4v3 weights: cached in `~/weights`, 5 download attempts with backoff (`curl --retry-all-errors`; a GitHub release download once failed with `curl: (22) ... error: 618`), sha256 `8dc7edb9…6292` verified → `REALESRGAN_WEIGHTS`
- Secrets passed: `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `GROQ_API_KEY`, `GEMINI_API_KEY`, SFTP, Telegram
- `workflow_dispatch` inputs: `quota` (→ `DAILY_QUOTA_OVERRIDE`; skips the log commit) and `skip_upload` (default true → `SKIP_SFTP_UPLOAD`). Scheduled runs get neither.
- Commits `data/niche_usage_log.json`, `data/subject_usage_log.json`, `logs/pipeline.log` after scheduled runs
- Uploads `output/*/ready/` (the only image backup) and `output/*/rejected/` as artifacts (7-day retention, `if: always()`)

## Adobe Stock SFTP

- Host: `sftp.contributor.adobestock.com` port 22
- SFTP unlocks after account is "qualified" (some approved images)
- New accounts: upload via web UI first at contributor.stock.adobe.com

## Known Issues

| Issue | Status |
|-------|--------|
| exiftool not on Windows PATH | Skip gracefully, log warning |
| SFTP creds not set | Skip upload, pipeline continues |
| Telegram creds not set | Skip notification, pipeline continues |
| Only 3 niches / 24 base prompts | Adobe "similar content" risk rises; subjects repeat every ~8 runs per niche. Add FLUX-tested prompts over time |
| FLUX text/signature artifacts, malformed objects | Not detected by QC — human glance (review note) |
| FLUX 1024² source | x4 output looks painterly at 100%; final size capped by `upscale_long_side` |
| Cloudflare 10k neurons/day | ~4-8 images/run ≈ 1300-2600 neurons (est. 330/image, one measurement); exhaustion (4006) stops the run red until 00:00 UTC. Don't spend the quota on test calls before a scheduled run |
| Slash in niche name breaks filename | Fixed — regex slug |
