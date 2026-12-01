# Stock Photo Pipeline

Daily automated pipeline: generate AI stock photos → upscale → embed metadata → upload to Adobe Stock.

**Stack (all free tiers, $0/month):** Cloudflare Workers AI FLUX.1 schnell · Real-ESRGAN general-x4v3 (local CPU) · Groq gpt-oss-120b / Gemini (prompts + metadata) · exiftool · paramiko · Google Drive · Telegram · GitHub Actions

---

## Architecture

```
run_daily.py
    └── pipeline.py
          ├── prompt_generator.py      — weighted niche rotation + LLM prompt expansion (llm_client)
          ├── image_generator.py       — Cloudflare FLUX.1 schnell 1024×1024 (tenacity retry, NSFW 8007 soften-retry)
          ├── qc_checker.py            — resolution / sharpness / exposure / saturation / contrast checks
          ├── upscaler.py              — Real-ESRGAN general-x4v3 on CPU, 4096² → downscaled to upscale_long_side + saturation guard
          ├── llm_client.py            — Groq → Gemini fallback (OpenAI-compatible, tenacity retry)
          ├── cost_tracker.py          — free-tier usage: FLUX neurons, LLM calls, upscale seconds
          ├── review_notes.py          — per-image review notes for report + Telegram
          ├── metadata_writer.py       — exiftool IPTC 2025.1 + Adobe Stock required fields
          ├── adobe_stock_uploader.py  — paramiko SFTP → sftp.contributor.adobestock.com
          ├── google_drive_uploader.py — OAuth2 upload to dated Drive subfolder (optional)
          ├── telegram_notifier.py     — sendPhoto summary with Drive link (optional)
          └── report.py               — daily summary + usage log
```

## Output Structure

```
output/YYYY-MM-DD/
├── generated/   # raw FLUX JPEG 1024×1024 + prompt sidecar .json
├── ready/       # Real-ESRGAN x4, downscaled to 2560×2560 (6.6 MP), metadata-tagged, SFTP-uploaded
└── rejected/    # failed QC
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
# local Real-ESRGAN: CPU-only torch + realesr-general-x4v3 weights (5 MB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
curl -fsSL -o realesr-general-x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
export REALESRGAN_WEIGHTS=$PWD/realesr-general-x4v3.pth   # required
# tests (fully mocked, no network/torch needed)
pip install -r requirements-dev.txt && python -m pytest -q
```

### 2. Install exiftool

- **Ubuntu/GitHub Actions:** `sudo apt-get install -y libimage-exiftool-perl`
- **Windows (local):** download from [exiftool.org](https://exiftool.org), rename to `exiftool.exe`, add to PATH

### 3. Configure environment

```bash
cp .env.example .env
# edit .env with real credentials
```

```env
CLOUDFLARE_ACCOUNT_ID=...      # Workers AI (FLUX)
CLOUDFLARE_API_TOKEN=...
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=...
ADOBE_STOCK_SFTP_USER=...
ADOBE_STOCK_SFTP_PASS=...

# optional — skip if not set
GOOGLE_OAUTH_CLIENT_ID=...
GOOGLE_OAUTH_CLIENT_SECRET=...
GOOGLE_OAUTH_REFRESH_TOKEN=...
GOOGLE_DRIVE_FOLDER_ID=...

TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

### 4. Edit config

`config/settings.yaml`:
```yaml
daily_quota: 3
contributor_name: "Your Name"
```

### 5. Run locally

```bash
python run_daily.py
```

---

## GitHub Actions

Cron: **08:00 ICT Mon/Wed/Fri** (`0 1 * * 1,3,5`)

Required secrets (Settings → Secrets → Actions):

| Secret | Required | Value |
|--------|----------|-------|
| `CLOUDFLARE_ACCOUNT_ID` | Yes | Cloudflare account ID (Workers AI, FLUX image generation) |
| `CLOUDFLARE_API_TOKEN` | Yes | Cloudflare API token with Workers AI permission |
| `GROQ_API_KEY` | Yes* | Groq key — prompt expansion + metadata |
| `GEMINI_API_KEY` | Yes* | Gemini key — LLM fallback (*at least one of the two) |
| `ADOBE_STOCK_SFTP_USER` | No | Adobe Stock contributor SFTP username |
| `ADOBE_STOCK_SFTP_PASS` | No | Adobe Stock contributor SFTP password |
| `GOOGLE_OAUTH_CLIENT_ID` | No | Google OAuth2 client ID |
| `GOOGLE_OAUTH_CLIENT_SECRET` | No | Google OAuth2 client secret |
| `GOOGLE_OAUTH_REFRESH_TOKEN` | No | Google OAuth2 refresh token |
| `GOOGLE_DRIVE_FOLDER_ID` | No | Target Drive folder ID |
| `TELEGRAM_BOT_TOKEN` | No | Telegram bot token (from @BotFather) |
| `TELEGRAM_CHAT_ID` | No | Telegram chat/channel ID |

Manual trigger: Actions → Daily Stock Photo Pipeline → Run workflow. Set the `quota` input to `1`
to time one image on the runner (the log prints `Upscaled → … in Ns` per image). A quota run is
capped at `daily_quota`, does not update or commit the niche/subject usage logs, and with
`skip_upload` (default on) does not upload to Adobe Stock.

There is no paid fallback: without the Cloudflare secrets the run stops early with a clear message.

---

## Adobe Stock SFTP Credentials

1. Apply at [contributor.stock.adobe.com](https://contributor.stock.adobe.com)
2. Wait for account approval (~1-3 days)
3. Go to **Upload** → scroll down → **"You can also import files using SFTP"** → **Learn More**
4. Generate password from contributor portal

> SFTP access unlocks after first images are approved. Use web UI upload initially.

---

## Niches (config/niches.yaml)

| Niche | Weight | Notes |
|-------|--------|-------|
| Authentic Cultural Scenes | 0.40 | Thai ingredients, garlands, dyed thread, baskets, silk — 8 prompts |
| Abstract Color Texture | 0.30 | linen, sand, paper, silk, pebbles, wood, slate — 9 prompts |
| Sustainable Sophistication | 0.30 | zero-waste pantry, linen, beeswax wraps, produce bags — 7 prompts |

Only subjects FLUX renders text-free (each base prompt was test-generated once and checked).
Equipment/instrument niches were removed: FLUX draws gibberish labels and toy-like mechanics.
Cooldown: 4 days per niche; with 3 niches a run still gets every niche (cooldown niches fill in).

---

## Cost (3 images/run)

| Item | Cost | Free limit |
|------|------|------------|
| Cloudflare FLUX.1 schnell (incl. QC-rejected images) | $0 | 10,000 neurons/day ≈ 100 images (~96 neurons/image) |
| Real-ESRGAN (local CPU on the Actions runner) | $0 | GitHub Actions minutes |
| Groq / Gemini prompts + metadata | $0 | free-tier rate limits |
| **Total** | **$0.00** | |

The report and Telegram message show each run's real usage (`cost_tracker`), e.g.
`Cost: $0.00 (FLUX x4 ~384/10000 neurons (3.8%), groq x8, upscale 70s)`.

---

## Legal Compliance

- AI disclosure: `XMP-iptcExt:DigitalSourceType=trainedAlgorithmicMedia` (Adobe Stock required)
- People fictional: `XMP-plus:ModelStatus=NotAModel`
- AI system declared: `XMP-iptcExt:AISystemUsed=Black Forest Labs FLUX.1 [schnell] via Cloudflare Workers AI`
- Prompt logged: `XMP-iptcExt:AIPromptInformation`
- No real faces in prompts — all niche templates specify objects/scenes only
