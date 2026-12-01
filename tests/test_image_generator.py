"""Cloudflare FLUX client — httpx.post is mocked, no network."""
import base64
import json

import httpx
import pytest

from src import cost_tracker, image_generator

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


def _resp(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("POST", "https://api.cloudflare.com/x"))


def _ok() -> httpx.Response:
    return _resp(200, {"result": {"image": base64.b64encode(JPEG).decode()}, "success": True, "errors": []})


def _err(status: int, code: int) -> httpx.Response:
    return _resp(status, {"success": False, "errors": [{"code": code, "message": "x"}], "result": None})


@pytest.fixture
def post(monkeypatch):
    """Scripted httpx.post: each call pops the next Response or raises the next exception."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-secret")
    monkeypatch.setattr(image_generator._call.retry, "sleep", lambda s: None)
    script: list = []
    calls: list = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(image_generator.httpx, "post", fake_post)
    return script, calls


def test_success_request_shape_and_usage(post):
    script, calls = post
    script.append(_ok())
    assert image_generator.generate_image("linen texture") == JPEG
    (call,) = calls
    assert call["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/acct123/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    assert call["headers"] == {"Authorization": "Bearer tok-secret"}
    assert call["json"] == {"prompt": "linen texture", "steps": 8}  # no width/height (400 code 5006)
    assert cost_tracker.counts() == {"cloudflare-flux": 1}


def test_429_and_5xx_are_retried(post):
    script, calls = post
    script += [_err(429, 3040), _err(503, 0), httpx.ConnectError("reset"), _ok()]
    assert image_generator.generate_image("p") == JPEG
    assert len(calls) == 4 and cost_tracker.counts() == {"cloudflare-flux": 1}


@pytest.mark.parametrize("body", [
    {"success": False, "errors": [{"code": 4006, "message": "AiError: daily free allocation used up"}]},
    {"success": False, "errors": [{"code": 0, "message": "you have used up your daily free allocation of 10,000 neurons"}]},
])
def test_daily_quota_4006_is_not_retried(post, body):
    script, calls = post
    script += [_resp(429, body), _ok()]
    with pytest.raises(image_generator.QuotaExhausted, match="resets 00:00 UTC"):
        image_generator.generate_image("p")
    assert len(calls) == 1 and cost_tracker.counts() == {}


def test_transient_429_still_retried(post):
    script, calls = post
    script += [_err(429, 3040), _err(429, 3040), _ok()]  # capacity/rate limit, not the daily quota
    assert image_generator.generate_image("p") == JPEG
    assert len(calls) == 3


def test_retries_give_up_after_4_attempts(post):
    script, calls = post
    script += [_err(500, 0)] * 4
    with pytest.raises(image_generator._Retryable):
        image_generator.generate_image("p")
    assert len(calls) == 4 and cost_tracker.counts() == {}


def test_nsfw_8007_retries_once_with_softened_prompt(post):
    script, calls = post
    script += [_err(400, 8007), _ok()]
    prompt = "Folded silk fabric on a bed, soft skin-tone palette"
    assert image_generator.generate_image(prompt) == JPEG
    assert len(calls) == 2
    softened = calls[1]["json"]["prompt"]
    assert softened != prompt and softened.startswith("Wholesome still life")
    assert "skin" not in softened.lower() and " bed" not in softened.lower() and "silk fabric" in softened


def test_nsfw_twice_gives_up(post):
    script, calls = post
    script += [_err(400, 8007), _err(400, 8007)]
    with pytest.raises(image_generator.NSFWFiltered):
        image_generator.generate_image("p")
    assert len(calls) == 2 and cost_tracker.counts() == {}


def test_other_400_not_retried(post):
    script, calls = post
    script.append(_err(400, 5006))
    with pytest.raises(image_generator.ImageGenError, match="5006"):
        image_generator.generate_image("p")
    assert len(calls) == 1


def test_missing_creds_raise_without_request(monkeypatch):
    monkeypatch.setattr(image_generator.httpx, "post", lambda *a, **k: pytest.fail("network"))
    assert not image_generator.creds_available()
    with pytest.raises(image_generator.ImageGenError, match="not set"):
        image_generator.generate_image("p")


def test_save_generated_keeps_jpeg_and_sidecar(tmp_path):
    path = image_generator.save_generated(JPEG, "prompt", "Abstract Color/Texture", tmp_path / "gen")
    assert path.suffix == ".jpg" and path.read_bytes() == JPEG
    assert "abstract_color_textu" in path.name and "/" not in path.name
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["model"] == "@cf/black-forest-labs/flux-1-schnell" and meta["size"] == "1024x1024"
