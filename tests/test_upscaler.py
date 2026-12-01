import io
import sys
import types

import numpy as np
import pytest
from PIL import Image

from src import cost_tracker, qc_checker, upscaler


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


def test_reduce_saturation_brings_over_cap_image_under():
    img = _sat_image(0.185)
    _, high0 = qc_checker._saturation_stats(img)
    assert high0 > qc_checker.MAX_HIGH_SAT_FRACTION
    out, info = upscaler.reduce_saturation(img)
    mean, high = qc_checker._saturation_stats(out)
    assert high <= qc_checker.MAX_HIGH_SAT_FRACTION - upscaler.SAT_MARGIN
    assert upscaler.SAT_FLOOR <= info["factor"] < 1.0 and info["after"] == (mean, high)


def test_reduce_saturation_stops_at_floor():
    img = _sat_image(0.5, color=(255, 0, 0))  # S=255; even x0.85 leaves S≈217 > 200
    _, info = upscaler.reduce_saturation(img)
    assert info["factor"] == pytest.approx(upscaler.SAT_FLOOR)
    assert info["after"][1] > qc_checker.MAX_HIGH_SAT_FRACTION  # QC will reject; no over-correction


def _fake_local(img):
    def run(weights, inp, outp):
        img.save(outp, "JPEG", quality=95)
    return run


def test_local_backend_used_when_weights_set(monkeypatch, tmp_path):
    monkeypatch.setenv("REALESRGAN_WEIGHTS", "/w/realesr-general-x4v3.pth")
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)
    monkeypatch.setattr(upscaler, "_upscale_local", _fake_local(_sat_image(0.185, size=(3072, 2048))))
    monkeypatch.setattr(upscaler, "_upscale_replicate", lambda *a: pytest.fail("replicate called"))
    out = upscaler.upscale(src, tmp_path / "ready" / "in.jpg")
    with Image.open(out) as im:
        assert im.format == "JPEG" and im.size == (3072, 2048)
    st = upscaler.last_stats
    assert st["backend"] == "local" and st["seconds"] >= 0 and st["saturation"]["factor"] < 1.0
    notes = upscaler.review(st)
    assert notes[0].startswith("upscale local") and any("saturation reduced" in n for n in notes)
    assert cost_tracker.counts() == {}


def test_untouched_output_not_reencoded(monkeypatch, tmp_path):
    monkeypatch.setenv("REALESRGAN_WEIGHTS", "/w")
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)
    monkeypatch.setattr(upscaler, "_upscale_local", _fake_local(_sat_image(0.1)))
    out = upscaler.upscale(src, tmp_path / "o.jpg")
    before = out.read_bytes()
    assert upscaler.last_stats["saturation"]["factor"] == 1.0
    assert upscaler.review(upscaler.last_stats) == [f"upscale local {upscaler.last_stats['seconds']:.0f}s"]
    assert out.read_bytes() == before


def test_local_failure_falls_back_to_replicate_only_with_token(monkeypatch, tmp_path):
    """Local raises → real _upscale_replicate (replicate module mocked) → cost recorded + note."""
    monkeypatch.setenv("REALESRGAN_WEIGHTS", "/w")
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)
    buf = io.BytesIO()
    _sat_image(0.1, size=(1200, 800)).save(buf, "JPEG")
    runs = []

    def fake_run(model, input):
        runs.append(model)
        return io.BytesIO(buf.getvalue())

    def no_torch(*a):
        raise ModuleNotFoundError("No module named 'torch'")

    monkeypatch.setitem(sys.modules, "replicate", types.SimpleNamespace(run=fake_run))
    monkeypatch.setattr(upscaler, "_upscale_local", no_torch)

    with pytest.raises(ModuleNotFoundError):  # no token → no silent paid fallback
        upscaler.upscale(src, tmp_path / "a.jpg")
    assert runs == []

    monkeypatch.setenv("REPLICATE_API_TOKEN", "t")
    out = upscaler.upscale(src, tmp_path / "b.jpg")
    assert runs == [upscaler.MODEL] and out.exists()
    assert cost_tracker.counts() == {"replicate-esrgan": 1}
    st = upscaler.last_stats
    assert st["backend"] == "replicate" and "ModuleNotFoundError" in st["fallback"]
    assert any("used Replicate" in n for n in upscaler.review(st))


@pytest.mark.parametrize("env", [{}, {"REALESRGAN_WEIGHTS": "/w", "UPSCALE_BACKEND": "replicate"}])
def test_replicate_when_no_weights_or_forced(monkeypatch, tmp_path, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    src = tmp_path / "in.png"
    _sat_image(0.1).save(src)
    called = []
    monkeypatch.setattr(upscaler, "_upscale_local", lambda *a: called.append("local"))
    monkeypatch.setattr(upscaler, "_upscale_replicate",
                        lambda i, o: (called.append("replicate"), _sat_image(0.1).save(o, "JPEG")))
    upscaler.upscale(src, tmp_path / "o.jpg")
    assert called == ["replicate"] and "fallback" not in upscaler.last_stats


def test_qc_reason_recorded(tmp_path):
    tiny = tmp_path / "t.png"
    Image.new("RGB", (10, 10)).save(tiny)
    assert qc_checker.check(tiny, tmp_path / "rej") is False
    assert qc_checker.last_reason.startswith("file too small")
