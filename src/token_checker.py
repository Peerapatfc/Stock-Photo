import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


def _check_image_gen() -> tuple[bool, str]:
    """Key presence only — a test generation would spend free-tier neurons."""
    missing = [k for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN") if not os.environ.get(k)]
    if missing:
        return False, f"not set: {', '.join(missing)} — no free image generation possible"
    return True, "Cloudflare FLUX.1 schnell credentials set"


def _check_llm() -> tuple[bool, str]:
    """Key presence only — no request, so Groq/Gemini free-tier quota isn't spent on checks."""
    from .llm_client import provider_chain

    chain = provider_chain()
    if not chain:
        return False, "no key for METADATA_PROVIDER chain (set GROQ_API_KEY and/or GEMINI_API_KEY)"
    return True, "providers: " + " → ".join(chain)


def _check_upscaler() -> tuple[bool, str]:
    weights = os.environ.get("REALESRGAN_WEIGHTS", "")
    if not weights:
        return False, "REALESRGAN_WEIGHTS not set (path to realesr-general-x4v3.pth)"
    if not os.path.isfile(weights):
        return False, f"REALESRGAN_WEIGHTS file not found: {weights}"
    return True, "local Real-ESRGAN general-x4v3"


def _check_google_drive() -> tuple[bool, str]:
    required = ("GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET",
                "GOOGLE_OAUTH_REFRESH_TOKEN", "GOOGLE_DRIVE_FOLDER_ID")
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        return False, f"not set: {', '.join(missing)}"
    try:
        data = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "client_id": os.environ["GOOGLE_OAUTH_CLIENT_ID"],
            "client_secret": os.environ["GOOGLE_OAUTH_CLIENT_SECRET"],
            "refresh_token": os.environ["GOOGLE_OAUTH_REFRESH_TOKEN"],
        }).encode()
        req = urllib.request.Request(
            "https://oauth2.googleapis.com/token",
            data=data,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
        if "access_token" not in body:
            return False, "token refresh returned no access_token"
        return True, "OK"
    except urllib.error.HTTPError as e:
        return False, f"Google OAuth refresh failed ({e.code})"
    except Exception as e:
        return False, f"Google Drive check failed: {e}"


def _check_telegram() -> tuple[bool, str]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token and not chat_id:
        return False, "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID not set"
    if not token:
        return False, "TELEGRAM_BOT_TOKEN not set"
    if not chat_id:
        return False, "TELEGRAM_CHAT_ID not set"
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/getMe",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
        if not body.get("ok"):
            return False, "getMe returned ok=false"
        username = body["result"].get("username", "?")
        return True, f"bot @{username}"
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return False, "TELEGRAM_BOT_TOKEN invalid (401)"
        return False, f"Telegram getMe returned {e.code}"
    except Exception as e:
        return False, f"Telegram check failed: {e}"


def run_checks() -> bool:
    """Check API tokens. Required tokens failure = abort. Optional = warn only."""
    required = [
        ("Image generation", _check_image_gen),
        ("LLM (metadata)", _check_llm),
        ("Upscaler", _check_upscaler),
    ]
    optional = [
        ("Google Drive", _check_google_drive),
        ("Telegram", _check_telegram),
    ]

    all_ok = True
    for name, fn in required:
        ok, msg = fn()
        if ok:
            log.info(f"[token_check] {name}: {msg}")
        else:
            log.error(f"[token_check] {name}: FAILED — {msg}")
            all_ok = False

    for name, fn in optional:
        ok, msg = fn()
        if ok:
            log.info(f"[token_check] {name}: {msg}")
        else:
            log.warning(f"[token_check] {name}: skipped — {msg}")

    return all_ok
