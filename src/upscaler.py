"""Real-ESRGAN upscaling.

UPSCALE_BACKEND=local (default): RealESRGAN_x4plus on CPU (PyTorch + spandrel, fp32), free.
    Input is resized to ~1MP, upscaled 4x in 128px tiles (~7 min/image on a 4-thread Mac),
    then resized down to TARGET_PIXELS (3072x2048 for the 3:2 gpt-image-2 output).
    Weights are downloaded once into REALESRGAN_CACHE_DIR (default .cache/realesrgan) and
    verified by size + sha256. REALESRGAN_WEIGHTS=<file> uses a local file instead (no check).
    If the local backend fails and REPLICATE_API_TOKEN is set, Replicate is used as fallback.
UPSCALE_BACKEND=replicate: previous paid backend (rollback).

Either way the output gets a saturation guard: ESRGAN raises the high-saturation fraction
by ~2 points, which pushed images over qc_checker.MAX_HIGH_SAT_FRACTION. See reduce_saturation().
"""
import hashlib
import logging
import math
import os
import shutil
import time
import urllib.request
from pathlib import Path

from PIL import Image

from . import cost_tracker, qc_checker

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent

MODEL = "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b"

WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
WEIGHTS_NAME = "RealESRGAN_x4plus.pth"
WEIGHTS_SIZE = 67040989  # matches the GitHub release asset size
# Upstream publishes no checksum. Pinned from a fresh download of WEIGHTS_URL (2026-12-01),
# identical to the copy used in the CPU spike.
WEIGHTS_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"

DOWNLOAD_TIMEOUT = 60  # seconds per socket operation (connect / each read)

TARGET_PIXELS = 3072 * 2048  # 6.3MP; exactly 3072x2048 for a 3:2 source
INPUT_PIXELS = 1_000_000     # ESRGAN input size (spike recipe: 1MP in → 16MP out)
TILE = 128
TILE_PAD = 16

# Saturation guard (see reduce_saturation)
SAT_STEP = 0.97      # multiply HSV saturation by this per iteration
SAT_FLOOR = 0.85     # never desaturate more than 15%
SAT_MARGIN = 0.005   # aim 0.5pt under the QC cap so JPEG encoding can't tip it over
MEAN_SAT_MARGIN = 2.0

_model = None
last_stats: dict = {}  # filled by upscale(): backend, seconds, saturation info, fallback


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def backend() -> str:
    b = os.environ.get("UPSCALE_BACKEND", "local").strip().lower() or "local"
    return b if b in ("local", "replicate") else "local"


# ---------------------------------------------------------------- weights

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _weights_ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size == WEIGHTS_SIZE and _sha256(path) == WEIGHTS_SHA256


def cache_dir() -> Path:
    return Path(os.environ.get("REALESRGAN_CACHE_DIR") or PROJECT_ROOT / ".cache" / "realesrgan")


def ensure_weights() -> Path:
    override = os.environ.get("REALESRGAN_WEIGHTS")
    if override:
        return Path(override)
    path = cache_dir() / WEIGHTS_NAME
    if _weights_ok(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    log.info(f"Downloading {WEIGHTS_NAME} → {path.parent}")
    try:
        with urllib.request.urlopen(WEIGHTS_URL, timeout=DOWNLOAD_TIMEOUT) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    size = tmp.stat().st_size
    if size != WEIGHTS_SIZE:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{WEIGHTS_NAME} size mismatch: got {size}, expected {WEIGHTS_SIZE}")
    digest = _sha256(tmp)
    if digest != WEIGHTS_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{WEIGHTS_NAME} sha256 mismatch: got {digest}")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------- local inference

def _load_model(weights: Path):
    import torch
    from spandrel import ModelLoader

    torch.set_num_threads(_env_int("UPSCALE_THREADS", 4))
    descriptor = ModelLoader(device="cpu").load_from_file(str(weights))
    descriptor.model.float()
    descriptor.train(False)  # inference mode
    return descriptor


def _tiled(arr, fn, scale: int, tile: int = TILE, pad: int = TILE_PAD):
    """Run fn over overlapping tiles of an HxWx3 float array and stitch the scale-x result.

    fn maps an hxwx3 tile to an (h*scale)x(w*scale)x3 tile. The pad gives the network
    context across seams; only the un-padded centre of each output tile is kept.
    """
    import numpy as np

    h, w, c = arr.shape
    out = np.zeros((h * scale, w * scale, c), dtype=np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, y1 = max(y - pad, 0), min(y + tile + pad, h)
            x0, x1 = max(x - pad, 0), min(x + tile + pad, w)
            o = fn(arr[y0:y1, x0:x1])
            ty, tx = (y - y0) * scale, (x - x0) * scale
            th, tw = min(tile, h - y) * scale, min(tile, w - x) * scale
            out[y * scale:y * scale + th, x * scale:x * scale + tw] = o[ty:ty + th, tx:tx + tw]
    return out


def _model_fn(descriptor):
    import numpy as np
    import torch

    def fn(tile_arr):
        x = torch.from_numpy(np.ascontiguousarray(tile_arr)).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            y = descriptor(x)
        return y.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()

    return fn


def _fit_size(orig: tuple[int, int], pixels: int) -> tuple[int, int]:
    s = math.sqrt(pixels / (orig[0] * orig[1]))
    return round(orig[0] * s), round(orig[1] * s)


def _upscale_local(input_path: Path) -> Image.Image:
    import numpy as np

    global _model
    if _model is None:
        _model = _load_model(ensure_weights())
    scale = int(getattr(_model, "scale", 4))

    with Image.open(input_path) as im:
        src = im.convert("RGB")
    orig = src.size
    if orig[0] * orig[1] > INPUT_PIXELS:
        src = src.resize(_fit_size(orig, INPUT_PIXELS), Image.LANCZOS)

    arr = np.asarray(src, dtype=np.float32) / 255.0
    out = _tiled(arr, _model_fn(_model), scale, _env_int("UPSCALE_TILE", TILE))
    img = Image.fromarray((out * 255.0).round().clip(0, 255).astype(np.uint8))

    target = _fit_size(orig, TARGET_PIXELS)
    if img.size[0] * img.size[1] > target[0] * target[1]:
        img = img.resize(target, Image.LANCZOS)  # downscale only — never a Pillow upscale
    return img


# ---------------------------------------------------------------- replicate

def _upscale_replicate(input_path: Path, output_path: Path) -> None:
    import replicate

    with open(input_path, "rb") as f:
        output = replicate.run(
            MODEL,
            input={"image": f, "scale": 4, "face_enhance": False},
        )
    cost_tracker.record("replicate-esrgan")

    if hasattr(output, "read"):
        img_bytes = output.read()
    else:
        with urllib.request.urlopen(str(output)) as resp:
            img_bytes = resp.read()
    output_path.write_bytes(img_bytes)


# ---------------------------------------------------------------- saturation guard

def _scale_saturation(img: Image.Image, k: float) -> Image.Image:
    """Multiply HSV saturation by k, keeping hue and value: c' = V - k*(V - c), V = max(r,g,b)."""
    import numpy as np

    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    v = a.max(axis=2, keepdims=True)
    out = v - k * (v - a)
    return Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8))


def reduce_saturation(
    img: Image.Image,
    max_high_frac: float = qc_checker.MAX_HIGH_SAT_FRACTION,
    max_mean: float = qc_checker.MAX_MEAN_SATURATION,
    step: float = SAT_STEP,
    floor: float = SAT_FLOOR,
) -> tuple[Image.Image, dict]:
    """Mildly desaturate only if the image would fail the post-upscale saturation QC.

    Uses the same metric as qc_checker (fraction of pixels with HSV-S > 200, mean S). Each
    iteration scales saturation of the *original* by step**n until both stats are under the
    caps minus a small margin, or the factor reaches `floor` (then QC decides). Returns the
    image and {factor, before: (mean, high), after: (mean, high)}; factor 1.0 = untouched.
    """
    mean0, high0 = qc_checker._saturation_stats(img)
    target_high, target_mean = max_high_frac - SAT_MARGIN, max_mean - MEAN_SAT_MARGIN
    info = {"factor": 1.0, "before": (mean0, high0), "after": (mean0, high0)}
    if high0 <= target_high and mean0 <= target_mean:
        return img, info

    k, out = 1.0, img
    while k > floor:
        k = max(k * step, floor)
        out = _scale_saturation(img, k)
        mean, high = qc_checker._saturation_stats(out)
        info.update(factor=round(k, 4), after=(mean, high))
        if high <= target_high and mean <= target_mean:
            break
    log.info(
        f"Saturation guard: x{k:.3f} — high_frac {high0:.1%}→{info['after'][1]:.1%}, "
        f"mean {mean0:.1f}→{info['after'][0]:.1f}"
    )
    return out, info


# ---------------------------------------------------------------- entry point

def review(stats: dict) -> list[str]:
    notes = []
    if "seconds" in stats:
        notes.append(f"upscale {stats.get('backend')} {stats['seconds']:.0f}s")
    if stats.get("fallback"):
        notes.append(stats["fallback"])
    sat = stats.get("saturation") or {}
    if sat.get("factor", 1.0) < 1.0:
        b, a = sat["before"], sat["after"]
        notes.append(f"saturation reduced x{sat['factor']:.2f} (high-sat {b[1]:.1%}→{a[1]:.1%})")
    return notes


def upscale(input_path: Path, output_path: Path) -> Path:
    global last_stats
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chosen = backend()
    stats: dict = {"backend": chosen}
    last_stats = stats
    t0 = time.monotonic()

    img = None
    if chosen == "local":
        log.info(f"Upscaling {input_path.name} via local Real-ESRGAN x4plus (CPU)...")
        try:
            img = _upscale_local(input_path)
        except Exception as e:
            if not os.environ.get("REPLICATE_API_TOKEN"):
                raise
            log.error(f"Local upscale failed ({e}) — falling back to Replicate", exc_info=True)
            stats.update(backend="replicate", fallback=f"local upscale failed ({type(e).__name__}: {e}); used Replicate")
            chosen = "replicate"

    if chosen == "replicate":
        log.info(f"Upscaling {input_path.name} via Real-ESRGAN (Replicate)...")
        _upscale_replicate(input_path, output_path)

    if img is not None:
        img, sat = reduce_saturation(img)
        img.save(output_path, "JPEG", quality=95, subsampling=0)
    else:
        with Image.open(output_path) as im:
            loaded = im.convert("RGB")
        img, sat = reduce_saturation(loaded)
        if sat["factor"] < 1.0:
            img.save(output_path, "JPEG", quality=95, subsampling=0)
    stats["saturation"] = sat
    stats["seconds"] = time.monotonic() - t0
    stats["size"] = img.size

    log.info(
        f"Upscaled → {output_path.name} {img.size[0]}x{img.size[1]} "
        f"({output_path.stat().st_size // 1024}KB) in {stats['seconds']:.1f}s [{stats['backend']}]"
    )
    return output_path
