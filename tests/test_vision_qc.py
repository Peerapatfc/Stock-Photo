import base64
import io
import json

import pytest
from PIL import Image

from src import llm_client, vision_qc


def _reply(**flags):
    base = {"lettering": False, "signature_or_watermark": False, "malformed_objects": False, "detail": ""}
    base.update(flags)
    return llm_client.Completion(json.dumps(base), "gemini", "m", fallback=False)


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"jpegbytes")
    return p


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    seen = {}

    def chat(messages, **kw):
        seen["messages"], seen["kw"] = messages, kw
        return seen["reply"]

    monkeypatch.setattr(llm_client, "chat", chat)
    return seen


def test_disabled_without_key_or_when_off(monkeypatch, img, tmp_path):
    assert vision_qc.check(img, tmp_path / "rej") is True
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("VISION_QC", "off")
    assert vision_qc.check(img, tmp_path / "rej") is True and img.exists()


def test_clean_image_passes_and_sends_gemini_only_image(gemini, img, tmp_path):
    gemini["reply"] = _reply()
    assert vision_qc.check(img, tmp_path / "rej") is True
    assert gemini["kw"]["providers"] == ["gemini"] and gemini["kw"]["json_mode"] is True
    assert gemini["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert vision_qc.last_reason == "" and vision_qc.last_notes == []


@pytest.mark.parametrize("flag,word", [("lettering", "lettering"), ("signature_or_watermark", "signature/watermark")])
def test_lettering_or_signature_rejects_and_moves_file(gemini, img, tmp_path, flag, word):
    gemini["reply"] = _reply(**{flag: True, "detail": "gibberish text on label"})
    rej = tmp_path / "rej"
    assert vision_qc.check(img, rej) is False
    assert word in vision_qc.last_reason and "gibberish" in vision_qc.last_reason
    assert not img.exists() and (rej / "a.jpg").exists()


def test_malformed_objects_only_adds_a_note(gemini, img, tmp_path):
    gemini["reply"] = _reply(malformed_objects=True, detail="fused fingers")
    assert vision_qc.check(img, tmp_path / "rej") is True and img.exists()
    assert vision_qc.last_notes == ["vision QC: possible malformed objects (fused fingers)"]


@pytest.mark.parametrize("failure", [llm_client.LLMUnavailable("down"), ValueError("bad")])
def test_fails_open_on_api_error(monkeypatch, img, tmp_path, failure):
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def boom(*a, **k):
        raise failure

    monkeypatch.setattr(llm_client, "chat", boom)
    assert vision_qc.check(img, tmp_path / "rej") is True and img.exists()
    assert vision_qc.last_notes == [f"vision QC skipped ({type(failure).__name__})"]


def test_unparsable_or_non_object_reply_fails_open(gemini, img, tmp_path):
    gemini["reply"] = llm_client.Completion("not json", "gemini", "m", fallback=False)
    assert vision_qc.check(img, tmp_path / "rej") is True
    gemini["reply"] = llm_client.Completion("[1]", "gemini", "m", fallback=False)
    assert vision_qc.check(img, tmp_path / "rej") is True


def test_llm_client_providers_pin_skips_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    with pytest.raises(llm_client.LLMUnavailable):  # gemini pinned but no key
        llm_client.chat([{"role": "user", "content": "x"}], providers=["gemini"])


@pytest.fixture
def big(tmp_path):
    p = tmp_path / "big.jpg"
    Image.new("RGB", (2560, 2560), "gray").save(p, "JPEG")
    return p


def test_upscaled_clean_image_sends_overview_and_full_size_crops(gemini, big, tmp_path):
    gemini["reply"] = llm_client.Completion('{"artifacts": false, "detail": ""}', "gemini", "m", fallback=False)
    assert vision_qc.check_upscaled(big, tmp_path / "rej") is True and big.exists()
    parts = gemini["messages"][0]["content"][1:]
    sizes = [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))).size for p in parts]
    assert sizes == [(1024, 1024)] + [(640, 640)] * 5
    assert gemini["kw"]["providers"] == ["gemini"]


def test_upscaled_artifacts_reject_and_move_file(gemini, big, tmp_path):
    gemini["reply"] = llm_client.Completion('{"artifacts": true, "detail": "mosaic grain texture"}', "gemini", "m",
                                            fallback=False)
    assert vision_qc.check_upscaled(big, tmp_path / "rej") is False
    assert vision_qc.last_reason == "vision QC: artifacts (mosaic grain texture)"
    assert not big.exists() and (tmp_path / "rej" / "big.jpg").exists()


def test_upscaled_fails_open_and_can_be_off(monkeypatch, gemini, big, tmp_path):
    gemini["reply"] = llm_client.Completion("not json", "gemini", "m", fallback=False)
    assert vision_qc.check_upscaled(big, tmp_path / "rej") is True and big.exists()
    assert vision_qc.last_notes == ["vision QC skipped (JSONDecodeError)"]
    monkeypatch.setenv("VISION_QC", "off")
    assert vision_qc.check_upscaled(big, tmp_path / "rej") is True and vision_qc.last_notes == []
