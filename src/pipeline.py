import logging
import os
import shutil
from datetime import date
from pathlib import Path

import yaml

from src import (
    adobe_stock_uploader,
    cost_tracker,
    google_drive_uploader,
    image_generator,
    metadata_writer,
    prompt_generator,
    qc_checker,
    report,
    telegram_notifier,
    upscaler,
)
from src.review_notes import ReviewNotes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent


def _load_settings() -> dict:
    with open(PROJECT_ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline() -> None:
    settings = _load_settings()
    today = date.today()
    today_str = today.isoformat()

    cost_tracker.reset()
    notes = ReviewNotes()

    quota = settings.get("daily_quota", 3)
    override = os.environ.get("DAILY_QUOTA_OVERRIDE", "").strip()
    if override:
        try:
            quota = max(1, int(override))
            log.info(f"DAILY_QUOTA_OVERRIDE → quota={quota}")
            notes.add_run(f"quota overridden to {quota} (DAILY_QUOTA_OVERRIDE)")
        except ValueError:
            log.warning(f"Ignoring invalid DAILY_QUOTA_OVERRIDE={override!r}")
    spare_buffer = settings.get("spare_buffer", 2)
    total_to_generate = quota + spare_buffer
    contributor_name = settings.get("contributor_name", "Contributor")

    sftp_user = os.environ.get("ADOBE_STOCK_SFTP_USER", "")
    sftp_pass = os.environ.get("ADOBE_STOCK_SFTP_PASS", "")
    skip_upload = not (sftp_user and sftp_pass)
    if skip_upload:
        log.warning("ADOBE_STOCK_SFTP_USER/PASS not set — skipping upload")
        notes.add_run("Adobe Stock SFTP upload skipped (credentials not set)")
    if not telegram_notifier.creds_available():
        notes.add_run("Telegram skipped (TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID not set)")

    niches_path = PROJECT_ROOT / "config" / "niches.yaml"
    log_path = PROJECT_ROOT / "data" / "niche_usage_log.json"
    output_root = PROJECT_ROOT / "output" / today_str
    pipeline_log = PROJECT_ROOT / "logs" / "pipeline.log"

    generated_dir = output_root / "generated"
    ready_dir = output_root / "ready"
    rejected_dir = output_root / "rejected"

    log.info(f"Pipeline start | date={today_str} quota={quota}")

    drive_folder_id, drive_link = google_drive_uploader.create_run_folder(today_str)
    if not drive_folder_id:
        notes.add_run("Google Drive backup skipped (credentials not set or folder creation failed)")

    prompts = prompt_generator.generate_prompts(niches_path, log_path, total_to_generate, today)

    results: dict[str, list] = {"ok": [], "failed": []}
    used_niches: list[str] = []

    for prompt_text, niche_name in prompts:
        if len(results["ok"]) >= quota:
            break
        log.info(f"--- [{niche_name}] ---")
        label = niche_name
        try:
            img_bytes = image_generator.generate_image(prompt_text)
            raw_path = image_generator.save_generated(img_bytes, prompt_text, niche_name, generated_dir)
            label = f"{niche_name} {raw_path.stem.split('_', 1)[0]}"

            if not qc_checker.check(raw_path, rejected_dir):
                reason = qc_checker.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"QC failed: {reason}"})
                notes.add(label, f"QC rejected: {reason}")
                continue

            ready_path = ready_dir / (raw_path.stem + ".jpg")
            try:
                upscaler.upscale(raw_path, ready_path)
            finally:
                for n in upscaler.review(upscaler.last_stats):
                    notes.add(label, n)

            if not qc_checker.check_post_upscale(ready_path, rejected_dir):
                reason = qc_checker.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"post-upscale QC failed: {reason}"})
                notes.add(label, f"post-upscale QC rejected: {reason}")
                continue

            meta_info = metadata_writer.write(ready_path, prompt_text, niche_name, contributor_name)
            for n in metadata_writer.review(meta_info or {}):
                notes.add(label, n)

            if not skip_upload:
                adobe_stock_uploader.upload(ready_path, sftp_user, sftp_pass)

            if drive_folder_id and not google_drive_uploader.upload(ready_path, drive_folder_id):
                notes.add(label, "Drive upload failed")

            results["ok"].append(str(ready_path))
            used_niches.append(niche_name)

        except Exception as e:
            log.error(f"Failed [{niche_name}]: {e}", exc_info=True)
            results["failed"].append({"niche": niche_name, "error": str(e)})
            notes.add(label, f"error: {type(e).__name__}: {str(e)[:200]}")

    prompt_generator.update_usage_log(log_path, used_niches, today)
    report.write(results, pipeline_log, notes)
    telegram_notifier.send_report(results, today_str, drive_link, notes)
