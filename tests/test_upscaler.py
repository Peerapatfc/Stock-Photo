import hashlib

import numpy as np
import pytest
from PIL import Image

from src import qc_checker, upscaler


def _sat_image(frac: float, color=(250, 40, 40), size=(600, 400)) -> Image.Image:
    """Muted background with a vivid block covering `frac` of the width."""
    a = np.empty((size[1], size[0], 3), dtype=np.uint8)
    a[:] = (150, 140, 130)
    a[:, : int(size[0] * frac)] = color
    return Image.fromarray(a)


def test_scale_saturation_keeps_hue_and_value():
    img = Image.fromarray(np.array([[[200, 100, 50]]], dtype=np.uint8))
    out = np.asarray(upscaler._scale_saturation(img, 0.5))[0, 0]
    assert tuple(out) == (200, 150, 125)  # V unchanged, S halved, channel order (hue) kept


def test_reduce_saturation_untouched_when_under_cap():
    img = _sat_image(0.10)
    out, info = upscaler.reduce_saturation(img)
    assert out is img and info["factor"] == 1.0


def test_reduce_saturation_brings_spike_case_under_cap():
    img = _sat_image(0.185)  # spike: 18.4-18.5% vs 18% cap
    _, high0 = qc_checker._saturation_stats(img)
    assert high0 > qc_checker.MAX_HIGH_SAT_FRACTION
    out, info = upscaler.reduce_saturation(img)
    mean, high = qc_checker._saturation_stats(out)
    assert high <= qc_checker.MAX_HIGH_SAT_FRACTION - upscaler.SAT_MARGIN
    assert upscaler.SAT_FLOOR <= info["factor"] < 1.0
    assert info["after"] == (mean, high)


def test_reduce_saturation_stops_at_floor():
    img = _sat_image(0.5, color=(255, 0, 0))  # S=255; even x0.85 leaves S≈217 > 200
    out, info = upscaler.reduce_saturation(img)
    assert info["factor"] == pytest.approx(upscaler.SAT_FLOOR)
    assert info["after"][1] > qc_checker.MAX_HIGH_SAT_FRACTION  # QC will reject; we don't over-correct


def test_tiled_matches_whole_image():
    rng = np.random.default_rng(0)
    arr = rng.random((40, 50, 3), dtype=np.float32)

    def nearest_x4(t):
        return t.repeat(4, axis=0).repeat(4, axis=1)

    out = upscaler._tiled(arr, nearest_x4, 4, tile=16, pad=4)
    assert out.shape == (160, 200, 3)
    np.testing.assert_array_equal(out, nearest_x4(arr))


def test_fit_size():
    assert upscaler._fit_size((1536, 1024), upscaler.TARGET_PIXELS) == (3072, 2048)
    w, h = upscaler._fit_size((1024, 1024), upscaler.TARGET_PIXELS)
    assert w * h >= 4_000_000


def test_ensure_weights_verifies_download(monkeypatch, tmp_path):
    payload = b"fake-weights"
    monkeypatch.setenv("REALESRGAN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(upscaler, "WEIGHTS_SIZE", len(payload))
    monkeypatch.setattr(upscaler, "WEIGHTS_SHA256", hashlib.sha256(payload).hexdigest())
    downloads = []

    def fake_retrieve(url, dest, data=payload):
        downloads.append(url)
        open(dest, "wb").write(data)

    monkeypatch.setattr(upscaler.urllib.request, "urlretrieve", fake_retrieve)
    path = upscaler.ensure_weights()
    assert path.read_bytes() == payload and len(downloads) == 1
    upscaler.ensure_weights()
    assert len(downloads) == 1  # cached + verified, no re-download

    path.unlink()
    monkeypatch.setattr(upscaler.urllib.request, "urlretrieve",
                        lambda url, dest: open(dest, "wb").write(b"tampered!!!!"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        upscaler.ensure_weights()
    assert not list(tmp_path.glob("*.part")) and not path.exists()


def test_upscale_local_writes_jpeg_with_stats(monkeypatch, tmp_path):
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)
    big = _sat_image(0.185, size=(3072, 2048))
    monkeypatch.setattr(upscaler, "_upscale_local", lambda p: big)
    out = upscaler.upscale(src, tmp_path / "ready" / "in.jpg")
    with Image.open(out) as im:
        assert im.format == "JPEG" and im.size == (3072, 2048)
    st = upscaler.last_stats
    assert st["backend"] == "local" and st["seconds"] >= 0 and st["saturation"]["factor"] < 1.0
    notes = upscaler.review(st)
    assert notes[0].startswith("upscale local") and any("saturation reduced" in n for n in notes)


def test_local_failure_falls_back_to_replicate(monkeypatch, tmp_path):
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)

    def boom(p):
        raise ImportError("No module named 'torch'")

    def fake_replicate(inp, outp):
        _sat_image(0.1, size=(1200, 800)).save(outp, "JPEG")

    monkeypatch.setattr(upscaler, "_upscale_local", boom)
    monkeypatch.setattr(upscaler, "_upscale_replicate", fake_replicate)
    with pytest.raises(ImportError):  # no token → no silent paid fallback, error surfaces
        upscaler.upscale(src, tmp_path / "a.jpg")
    monkeypatch.setenv("REPLICATE_API_TOKEN", "t")
    upscaler.upscale(src, tmp_path / "b.jpg")
    assert upscaler.last_stats["backend"] == "replicate"
    assert any("used Replicate" in n for n in upscaler.review(upscaler.last_stats))


def test_qc_reason_recorded(tmp_path):
    tiny = tmp_path / "t.png"
    Image.new("RGB", (10, 10)).save(tiny)
    assert qc_checker.check(tiny, tmp_path / "rej") is False
    assert qc_checker.last_reason.startswith("file too small")
