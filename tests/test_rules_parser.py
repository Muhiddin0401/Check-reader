"""LLM'siz qoidalar (rules_parser) testlari: internet va Tesseract kerak emas."""

from decimal import Decimal

from check_reader.metrics import ocr_price_recall
from check_reader.rules_parser import OcrRulesReader, parse_amount, parse_text
from check_reader.schema import Receipt

OCR = """SAMS
J.STB PROMO 17,500
2 Y.B.BAT 46.000
Y.BASO PROM 27500
TOTAL 91,000
CASH 100,000
CHANGE 9,000"""


def test_sonlarni_oqish():
    assert parse_amount("17,500") == Decimal("17500")
    assert parse_amount("46.000") == Decimal("46000")
    assert parse_amount("12 500,00") == Decimal("12500.00")
    assert parse_amount("1,500.00") == Decimal("1500.00")


def test_chek_matnidan_mahsulot_va_jami():
    r = parse_text(OCR)
    assert [i.name for i in r.items] == ["J.STB PROMO", "Y.B.BAT", "Y.BASO PROM"]
    assert r.items[1].quantity == 2
    assert r.total == Decimal("91000") and r.total_matches()


def test_jami_topilmasa_tekshiruv_aldanmaydi():
    # Jami topilmasa 0 qoladi: yig'indini jami deb yozsak, tekshiruv doim "mos" chiqardi.
    r = parse_text("Non 4500\nSut 12000")
    assert r.total == 0 and not r.total_matches()


def test_reader_llm_chaqirmaydi(image_path):
    res = OcrRulesReader(ocr_fn=lambda path, preprocess: OCR).read(image_path)
    assert res.llm_calls == 0 and res.input_tokens == 0 and res.model == "none"


def test_ocr_shifti():
    gold = Receipt.model_validate({"items": [{"name": "a", "line_total": "17500"}, {"name": "b", "line_total": "999"}], "total": "18499"})
    assert ocr_price_recall(gold, OCR) == (1, 2)
