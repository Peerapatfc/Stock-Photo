# CLAUDE.md — Stock Photo Pipeline

## Project Goal

Daily pipeline: gpt-image-2 → Real-ESRGAN general-x4v3 upscale (local CPU, free) → IPTC metadata (Groq LLM) → Adobe Stock SFTP upload → Google Drive backup → Telegram notification.
Target: 3 images/day, ~$4.56/month cost, sell on Adobe Stock at 33% royalty.

## Key Constraints

- **No `response_format` param on gpt-image-2** — not supported, omit it. Handle both `b64_json` and URL responses.
- **Niche slugs use `re.sub(r"[^\w]", "_", name)`** — slash in "Technical/Industrial Trades" breaks file paths.
- **exiftool required for metadata** — gracefully skip (log warning) if not found, don't crash pipeline.
- **SFTP skipped when credentials missing** — `ADOBE_STOCK_SFTP_USER/PASS` not set = pipeline continues without upload.
- **Google Drive skipped when credentials missing** — all 4 `GOOGLE_OAUTH_*` + `GOOGLE_DRIVE_FOLDER_ID` must be set; any missing = skip gracefully.
- **Telegram skipped when credentials missing** — `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` both required; sends photo of first successful image.
- **Real-ESRGAN, never a Pillow upscale** — Adobe Stock detects and rejects simple LANCZOS upscaling. Upscaling is **local and free**: `realesr-general-x4v3` (SRVGGNetCompact, plain CPU torch) at full 1536x1024 input → 4x → resized *down* to 3072x2048, used whenever `REALESRGAN_WEIGHTS` points at the weights (the workflow downloads them, sha256-checked, and caches them). ~20 s/image on a 4-thread Mac. Replicate (paid) only if `REALESRGAN_WEIGHTS` is unset, `UPSCALE_BACKEND=replicate`, or local fails and `REPLICATE_API_TOKEN` is set.
- **Saturation guard, not a looser QC** — ESRGAN nudges the high-saturation fraction up (+0.4–1.2pt measured); `upscaler.reduce_saturation` scales HSV-S (x0.97 steps, floor 0.85) only when the output would fail `check_post_upscale`, otherwise it is a no-op. Don't raise `MAX_HIGH_SAT_FRACTION` instead.
- **LLM text calls go through `src/llm_client.py`** — Groq `openai/gpt-oss-120b` (free, quota shared org-wide) → Gemini (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`, unverified) → gpt-4o-mini (paid, last resort). Falls back on any API error except a plain 400; fallbacks show up in review notes. If expansion fails entirely, the base prompt is used. Never call `OpenAI()` chat directly; gpt-image-2 stays on OpenAI.
- **Manual runs never touch rotation state** — `DAILY_QUOTA_OVERRIDE` (capped at `daily_quota`) ⇒ no write to `data/niche_usage_log.json` / `subject_usage_log.json` and no commit; `SKIP_SFTP_UPLOAD=true` skips Adobe upload.
- **Costs come from `cost_tracker`** — call `cost_tracker.record()` after every paid call (incl. QC-rejected images); reports never estimate from `len(ok)`.
- **Review notes** — per-image reasons (QC metrics via `qc_checker.last_reason`, keyword shortfall, skips, fallbacks, saturation, upscale seconds) are collected in `ReviewNotes` and appended to `report.py` + Telegram.
- **Tests**: `pip install -r requirements-dev.txt && python -m pytest -q` — fully mocked, no network/torch.
- **All prompts must avoid real faces** — reduces Adobe Stock rejection risk and contributor rating damage.
- **`google_drive_uploader.create_run_folder` returns `(folder_id, link)` tuple** — both values needed; link passed to Telegram notifier.

## Architecture

```
run_daily.py → pipeline.py (error-isolated per image)
  prompt_generator → image_generator → qc_checker → upscaler → metadata_writer → adobe_stock_uploader → google_drive_uploader → report → telegram_notifier
  shared: llm_client (prompt_generator, metadata_writer), cost_tracker, review_notes
```

Each image wrapped in try/except — one failure doesn't stop the batch.

## Config Files

- `config/settings.yaml` — `daily_quota`, `contributor_name`, `upscale_model`
- `config/niches.yaml` — 4 niches with weights, cooldown_days, base_prompts, constraints
- `data/niche_usage_log.json` — tracks which niches used per date, committed back to repo by GitHub Actions
- `data/subject_usage_log.json` — last-used date per base prompt; `prompt_generator` picks the least-recently-used subject per niche so Adobe doesn't reject repeats as "similar content". Also committed by GitHub Actions.
- `data/market_insights.json` — competition/demand proxies measured from Adobe Stock public search (method + caveats: `docs/market_research_th.md`). `src/market_insights.py` turns it into per-niche weight multipliers (0.6–1.5, ignored if >60 days old) used by `prompt_generator`, and `keyword_hints` used by `metadata_writer`. Refreshed weekly (Sun 10:00 local) by the `adobe-stock-market-research` Claude scheduled task, which commits only this file. `market_terms` in `niches.yaml` lists what it measures.
- Metadata follows Adobe's guidance: title ideally < 70 chars, 30 keywords with the 10 most buyer-relevant first.
- `config/niches.yaml` base prompts must be mid-tone and evenly lit (no black velvet/dark rooms/UV/arc glow, no pure-white backdrops) — QC rejects clipped highlights, crushed blacks and contrast ratio > 10. Don't reuse subjects Adobe already rejected as similar (PCBs, fiber optics, CNC, welding, pellets, lithium cells, Thai loom/lacquerware/ceramics, wind turbines).

## Environment Variables

```
OPENAI_API_KEY            — gpt-image-2 (+ gpt-4o-mini only if METADATA_PROVIDER=openai)
GROQ_API_KEY              — prompt expansion + metadata (default provider)
GEMINI_API_KEY            — LLM fallback; GEMINI_MODEL overrides the (unverified) default model id
METADATA_PROVIDER         — groq (default) | gemini | openai (rollback)
GROQ_FALLBACK             — auto: groq→gemini→openai (default) | gemini: gemini→openai | none
SKIP_SFTP_UPLOAD          — true = skip Adobe upload (workflow_dispatch input `skip_upload`, default true)
REALESRGAN_WEIGHTS        — path to realesr-general-x4v3.pth → local CPU upscaling (set by the workflow)
UPSCALE_BACKEND           — replicate = force Replicate rollback (default: local when weights are set)
REPLICATE_API_TOKEN       — only for the Replicate rollback / local-failure fallback (optional)
DAILY_QUOTA_OVERRIDE      — overrides daily_quota (workflow_dispatch input `quota`)
ADOBE_STOCK_SFTP_USER     — contributor SFTP username (optional)
ADOBE_STOCK_SFTP_PASS     — contributor SFTP password (optional)
GOOGLE_OAUTH_CLIENT_ID    — Google Drive OAuth2 (optional)
GOOGLE_OAUTH_CLIENT_SECRET
GOOGLE_OAUTH_REFRESH_TOKEN
GOOGLE_DRIVE_FOLDER_ID    — target Drive folder ID (optional)
TELEGRAM_BOT_TOKEN        — Telegram bot (optional)
TELEGRAM_CHAT_ID          — chat/channel to notify (optional)
```

## Niche Rotation Logic

`prompt_generator.py` filters niches used within `cooldown_days`, then weighted random sample without replacement up to `daily_quota`. Saves selection to `data/niche_usage_log.json`.

## Metadata Standard

IPTC 2025.1 via exiftool ≥ 13.40 (`XMP-iptcExt` namespace). Falls back to basic fields if full write fails.
Required Adobe Stock fields: `Title`, `Description`, `Keywords`, `DigitalSourceType=trainedAlgorithmicMedia`, `By-line`.

## GitHub Actions

- Cron: `0 1 * * 1,3,5` (Mon/Wed/Fri 08:00 ICT)
- Installs exiftool via `apt-get install -y libimage-exiftool-perl`
- Installs CPU-only torch (PyTorch CPU index, not in requirements.txt) and realesr-general-x4v3 weights (sha256-checked, cached in `~/weights`) → `REALESRGAN_WEIGHTS`; caches pip; `timeout-minutes: 60`
- `workflow_dispatch` inputs: `quota` (→ `DAILY_QUOTA_OVERRIDE`; `1` times a real runner, skips the log commit) and `skip_upload` (default true → `SKIP_SFTP_UPLOAD`). Scheduled runs get neither.
- Commits `data/niche_usage_log.json` + `logs/pipeline.log` back to repo after each run
- Uploads `output/*/ready/` as artifact (7-day retention)

## Adobe Stock SFTP

- Host: `sftp.contributor.adobestock.com` port 22
- SFTP unlocks after account is "qualified" (some approved images)
- New accounts: upload via web UI first at contributor.stock.adobe.com

## Known Issues

| Issue | Status |
|-------|--------|
| exiftool not on Windows PATH | Skip gracefully, log warning |
| SFTP creds not set | Skip upload, pipeline continues |
| Google Drive creds not set | Skip upload, pipeline continues |
| Telegram creds not set | Skip notification, pipeline continues |
| gpt-image-2 400 on response_format | Fixed — param removed |
| Slash in niche name breaks filename | Fixed — regex slug |
