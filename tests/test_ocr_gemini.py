import shutil

import numpy as np

import pytest
from fakes import fake_client
from PIL import Image

from check_reader.gemini_llm import GeminiLLM
from check_reader.ocr import preprocess_for_ocr
from check_reader.ocr_gemini import OcrGeminiReader

GOOD = '{"items": [{"name": "Non", "line_total": "4500"}], "total": "4500"}'


def test_ocr_matni_llm_ga_boradi(image_path):
    client = fake_client([GOOD])
    reader = OcrGeminiReader(
        GeminiLLM(client=client, model="fake"),
        ocr_fn=lambda path, preprocess: "Non 1 d. 4 500 so'm\nJAMI 4 500",
    )
    result = reader.read(image_path)
    sent = client.models.calls[0][0]
    assert "<receipt_text>" in sent and "JAMI 4 500" in sent
    assert result.method == "ocr" and result.ocr_text.startswith("Non")
    assert result.receipt.total_matches()


def test_kichik_rasm_ocr_uchun_kattalashadi():
    out = preprocess_for_ocr(Image.new("RGB", (300, 600), "white"))
    assert out.width == 1800 and out.mode == "L"
    assert set(np.unique(np.asarray(out)).tolist()) <= {0, 255}  # adaptiv threshold: faqat oq va qora


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract o'rnatilmagan")
def test_haqiqiy_tesseract(tmp_path):
    from PIL import ImageDraw

    from check_reader.ocr import ocr_image

    img = Image.new("RGB", (600, 120), "white")
    ImageDraw.Draw(img).text((10, 40), "JAMI 47000", fill="black")
    path = tmp_path / "t.png"
    img.save(path)
    assert "47000" in ocr_image(path).replace(" ", "")
