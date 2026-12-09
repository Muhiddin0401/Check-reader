"""Vision reader va GeminiLLM testlari (soxta client bilan)."""

from decimal import Decimal

import pytest
from fakes import fake_client
from google.genai import errors

from check_reader.gemini_llm import GeminiLLM
from check_reader.vision_gemini import GeminiVisionReader

GOOD = '{"items": [{"name": "Вода", "line_total": "9000"}, {"name": "Рис", "line_total": "22000"}], "total": "31000"}'
MISSING = '{"items": [{"name": "Вода", "line_total": "9000"}], "total": "31000"}'


def make(replies, **kw):
    client = fake_client(replies)
    reader = GeminiVisionReader(GeminiLLM(client=client, model="fake"), **kw)
    return reader, client.models


def test_json_receipt_ga_aylanadi(image_path):
    reader, _ = make([GOOD])
    result = reader.read(image_path)
    assert result.receipt.items[0].line_total == Decimal("9000")
    assert result.receipt.total_matches()
    assert result.input_tokens == 1000 and result.llm_calls == 1


def test_429_da_qayta_urinadi(image_path):
    reader, models = make([errors.APIError(429, {"error": {"message": "limit"}}), GOOD])
    assert reader.read(image_path).receipt.total == Decimal("31000")
    assert len(models.calls) == 2


def test_403_da_qayta_urinmaydi(image_path):
    reader, models = make([errors.APIError(403, {"error": {"message": "bad key"}})])
    with pytest.raises(errors.APIError):
        reader.read(image_path)
    assert len(models.calls) == 1


def test_self_correction_tuzatadi(image_path):
    reader, models = make([MISSING, GOOD], self_correct=True)
    result = reader.read(image_path)
    assert result.corrected and result.llm_calls == 2
    assert len(result.receipt.items) == 2
    # Ikkinchi so'rovda modelga xatoning aniq raqamlari ko'rsatilgan.
    assert "9000" in models.calls[1][-1] and "31000" in models.calls[1][-1]


def test_self_correction_yomonlashtirmaydi(image_path):
    # Ikkinchi javob ham mos kelmasa, birinchisi saqlanadi.
    reader, _ = make([MISSING, MISSING], self_correct=True)
    result = reader.read(image_path)
    assert not result.corrected and result.llm_calls == 2


def test_summa_mos_bolsa_ikkinchi_sorov_yoq(image_path):
    reader, models = make([GOOD], self_correct=True)
    reader.read(image_path)
    assert len(models.calls) == 1


def test_prepare_false_asl_rasmni_yuboradi(image_path):
    reader, models = make([GOOD], prepare=False)
    reader.read(image_path)
    assert models.calls[0][0].inline_data.mime_type == "image/png"


def test_503_va_tarmoq_xatosida_qayta_urinadi(image_path):
    # httpx'ning tarmoq xatosini taqlid qilamiz (modul nomi bo'yicha aniqlanadi).
    RemoteProtocolError = type("RemoteProtocolError", (Exception,), {"__module__": "httpx"})

    reader, models = make([
        errors.APIError(503, {"error": {"message": "high demand"}}),
        RemoteProtocolError("Server disconnected"),
        GOOD,
    ])
    assert reader.read(image_path).receipt.total == Decimal("31000")
    assert len(models.calls) == 3


def test_server_aytgan_vaqt_kutiladi():
    from check_reader.gemini_llm import _wait_seconds

    e = errors.APIError(429, {"error": {"message": "Please retry in 56.37s."}})
    assert _wait_seconds(e, 0) > 56
