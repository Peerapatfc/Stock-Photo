# Stock Photo Pipeline

Daily automated pipeline: generate AI stock photos → upscale → embed metadata → upload to Adobe Stock.

**Stack:** gpt-image-2 · Real-ESRGAN general-x4v3 (local CPU; Replicate as rollback) · Groq gpt-oss-120b / Gemini (metadata) · exiftool · paramiko · Google Drive · Telegram · GitHub Actions

---

## Architecture

```
run_daily.py
    └── pipeline.py
          ├── prompt_generator.py      — weighted niche rotation + LLM prompt expansion (llm_client)
          ├── image_generator.py       — gpt-image-2 medium 1536×1024 (tenacity retry)
          ├── qc_checker.py            — resolution / filesize / color mode checks
          ├── upscaler.py              — Real-ESRGAN general-x4v3 on CPU (or Replicate) → 3072×2048 + saturation guard
          ├── llm_client.py            — Groq → Gemini fallback (OpenAI-compatible, tenacity retry)
          ├── cost_tracker.py          — counts paid calls actually made
          ├── review_notes.py          — per-image review notes for report + Telegram
          ├── metadata_writer.py       — exiftool IPTC 2025.1 + Adobe Stock required fields
          ├── adobe_stock_uploader.py  — paramiko SFTP → sftp.contributor.adobestock.com
          ├── google_drive_uploader.py — OAuth2 upload to dated Drive subfolder (optional)
          ├── telegram_notifier.py     — sendPhoto summary with Drive link (optional)
          └── report.py               — daily summary + cost log
```

## Output Structure

```
output/YYYY-MM-DD/
├── generated/   # raw PNG 1536×1024
├── upscaled/    # 3072×2048 JPEG from Real-ESRGAN
├── ready/       # metadata-tagged, SFTP-uploaded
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
export REALESRGAN_WEIGHTS=$PWD/realesr-general-x4v3.pth   # unset = Replicate (paid)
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
OPENAI_API_KEY=sk-...
REPLICATE_API_TOKEN=r8_...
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
| `OPENAI_API_KEY` | Yes | OpenAI API key (gpt-image-2) |
| `GROQ_API_KEY` | Yes* | Groq key — prompt expansion + metadata |
| `GEMINI_API_KEY` | Yes* | Gemini key — LLM fallback (*at least one of the two) |
| `REPLICATE_API_TOKEN` | No | Only for the `UPSCALE_BACKEND=replicate` rollback or as fallback if local upscaling fails |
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

Rollback without a code change: set env `METADATA_PROVIDER=openai` (gpt-4o-mini) and/or
`UPSCALE_BACKEND=replicate` in the workflow's "Run pipeline" step.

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
| Authentic Cultural Scenes | 0.35 | Thai festivals, local food — no faces |
| Technical/Industrial Trades | 0.30 | Machinery, tools, equipment |
| Sustainable Sophistication | 0.20 | Eco-luxury, solar, clean materials |
| Retrofuturism | 0.15 | 80s/90s neon, holographic objects |

Cooldown: 3 days per niche — prevents "similar content" rejection

---

## Cost Estimate (3 images/day)

| Item | Cost/day | Cost/month |
|------|----------|------------|
| gpt-image-2 (incl. QC-rejected images) | $0.123+ | $3.69+ |
| Real-ESRGAN (local CPU) | $0 | $0 |
| Groq / Gemini metadata (free tier) | $0 | $0 |
| **Total** | **~$0.12+** | **~$3.7+** |

(Monthly figures assume 3 images/day × 30 days, as before.)

The report and Telegram message show the real cost of each run (`cost_tracker`: every paid
call actually made), not this estimate.

Break-even: ~14 downloads/month at 33% Adobe Stock royalty

---

## Legal Compliance

- AI disclosure: `XMP-iptcExt:DigitalSourceType=trainedAlgorithmicMedia` (Adobe Stock required)
- People fictional: `XMP-plus:ModelStatus=NotAModel`
- AI system declared: `XMP-iptcExt:AISystemUsed=OpenAI gpt-image-2`
- Prompt logged: `XMP-iptcExt:AIPromptInformation`
- No real faces in prompts — all niche templates specify objects/scenes only
