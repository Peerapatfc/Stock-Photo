import logging
import os
import shutil
from datetime import date
from pathlib import Path

import yaml

from src import (
    adobe_stock_uploader,
    cost_tracker,
    image_generator,
    metadata_writer,
    prompt_generator,
    qc_checker,
    report,
    telegram_notifier,
    upscaler,
    vision_qc,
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

    if not image_generator.creds_available():
        raise SystemExit(
            "CLOUDFLARE_ACCOUNT_ID/CLOUDFLARE_API_TOKEN not set — no free image generation available, stopping."
        )

    cost_tracker.reset()
    notes = ReviewNotes()
    # FLUX can draw pseudo-text, signatures or malformed objects that pixel QC can't see.
    notes.add_run("FLUX output: glance at each image for text/signature artifacts or malformed objects before it sells")

    quota = settings.get("daily_quota", 3)
    # Manual (workflow_dispatch) runs set DAILY_QUOTA_OVERRIDE. They are capped at the configured
    # quota and never write data/niche_usage_log.json / subject_usage_log.json, so a timing run
    # doesn't change the scheduled rotation.
    override = os.environ.get("DAILY_QUOTA_OVERRIDE", "").strip()
    manual_run = bool(override)
    if manual_run:
        try:
            quota = min(max(1, int(override)), quota)
        except ValueError:
            log.warning(f"Invalid DAILY_QUOTA_OVERRIDE={override!r} — keeping quota={quota}")
        log.info(f"DAILY_QUOTA_OVERRIDE → quota={quota} (usage logs not updated)")
        notes.add_run(f"manual run: quota {quota} (DAILY_QUOTA_OVERRIDE), usage logs not updated")
    spare_buffer = settings.get("spare_buffer", 2)
    total_to_generate = quota + spare_buffer
    contributor_name = settings.get("contributor_name", "Contributor")

    sftp_user = os.environ.get("ADOBE_STOCK_SFTP_USER", "")
    sftp_pass = os.environ.get("ADOBE_STOCK_SFTP_PASS", "")
    skip_upload = not (sftp_user and sftp_pass)
    if os.environ.get("SKIP_SFTP_UPLOAD", "").strip().lower() in ("1", "true", "yes"):
        skip_upload = True
        log.warning("SKIP_SFTP_UPLOAD set — skipping Adobe Stock upload")
        notes.add_run("Adobe Stock SFTP upload skipped (SKIP_SFTP_UPLOAD)")
    elif skip_upload:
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

    prompts = prompt_generator.generate_prompts(
        niches_path, log_path, total_to_generate, today, persist=not manual_run
    )
    for n in prompt_generator.last_notes:
        notes.add_run(n)

    results: dict[str, list] = {"ok": [], "failed": []}
    used_niches: list[str] = []

    for prompt_text, niche_name in prompts:
        if len(results["ok"]) >= quota:
            break
        log.info(f"--- [{niche_name}] ---")
        label = niche_name
        try:
            try:
                img_bytes = image_generator.generate_image(prompt_text)
            except image_generator.QuotaExhausted:
                # Every further call would fail the same way: stop instead of looping over prompts.
                log.error("Cloudflare daily free neuron quota exhausted — stopping generation")
                results["failed"].append({"niche": niche_name, "error": "Cloudflare daily free neuron quota exhausted"})
                notes.add_run(
                    "Cloudflare daily free neuron quota exhausted (resets 00:00 UTC) — "
                    + ("no images generated" if not results["ok"] else "stopped generating early")
                )
                break
            raw_path = image_generator.save_generated(img_bytes, prompt_text, niche_name, generated_dir)
            label = f"{niche_name} {raw_path.stem.split('_', 1)[0]}"

            if not qc_checker.check(raw_path, rejected_dir):
                reason = qc_checker.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"QC failed: {reason}"})
                notes.add(label, f"QC rejected: {reason}")
                continue

            vision_ok = vision_qc.check(raw_path, rejected_dir)
            for n in vision_qc.last_notes:
                notes.add(label, n)
            if not vision_ok:
                reason = vision_qc.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"QC failed: {reason}"})
                notes.add(label, f"QC rejected: {reason}")
                continue

            ready_path = ready_dir / (raw_path.stem + ".jpg")
            try:
                upscaler.upscale(raw_path, ready_path, settings.get("upscale_long_side"))
            finally:
                for n in upscaler.review(upscaler.last_stats):
                    notes.add(label, n)

            if not qc_checker.check_post_upscale(ready_path, rejected_dir):
                reason = qc_checker.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"post-upscale QC failed: {reason}"})
                notes.add(label, f"post-upscale QC rejected: {reason}")
                continue

            artifacts_ok = vision_qc.check_upscaled(ready_path, rejected_dir)
            for n in vision_qc.last_notes:
                notes.add(label, n)
            if not artifacts_ok:
                reason = vision_qc.last_reason or "unknown"
                results["failed"].append({"niche": niche_name, "error": f"post-upscale QC failed: {reason}"})
                notes.add(label, f"post-upscale QC rejected: {reason}")
                continue

            meta_info = metadata_writer.write(ready_path, prompt_text, niche_name, contributor_name)
            for n in metadata_writer.review(meta_info or {}):
                notes.add(label, n)

            if not skip_upload:
                adobe_stock_uploader.upload(ready_path, sftp_user, sftp_pass)

            results["ok"].append(str(ready_path))
            used_niches.append(niche_name)

        except Exception as e:
            log.error(f"Failed [{niche_name}]: {e}", exc_info=True)
            results["failed"].append({"niche": niche_name, "error": str(e)})
            notes.add(label, f"error: {type(e).__name__}: {str(e)[:200]}")

    if not manual_run and results["ok"]:
        prompt_generator.update_usage_log(log_path, used_niches, today)
    report.write(results, pipeline_log, notes)
    telegram_notifier.send_report(results, today_str, notes)
    if not results["ok"]:
        # Red run: a scheduled run must never "succeed" with nothing. Report/Telegram went out first;
        # the workflow's usage-log commit step only runs on success.
        raise SystemExit(f"Pipeline produced 0 images ({len(results['failed'])} failed) — failing the run")
