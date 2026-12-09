"""Sxema to'g'ri ishlashini tekshiruvchi testlar. Ishga tushirish: uv run pytest"""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from check_reader.schema import Item, Receipt


def test_json_dan_chek_yaratish():
    # LLM odatda shunday JSON qaytaradi: narxlar ba'zan son, ba'zan matn bo'ladi.
    data = {
        "store_name": "Korzinka",
        "items": [
            {"name": "Non", "quantity": 2, "unit_price": "3500", "line_total": 7000},
            {"name": "Молоко 1л", "line_total": "12500.00"},
        ],
        "total": 19500,
    }
    receipt = Receipt.model_validate(data)

    # Pydantic matnni ham, sonni ham Decimal'ga aylantirdi.
    assert receipt.items[1].line_total == Decimal("12500")
    # quantity berilmagan bo'lsa, standart qiymat 1.
    assert receipt.items[1].quantity == 1
    assert receipt.items_sum() == Decimal("19500")
    assert receipt.total_matches()


def test_summa_mos_kelmasa_false():
    receipt = Receipt(items=[Item(name="Choy", line_total=Decimal("15000"))], total=Decimal("20000"))
    assert not receipt.total_matches()


def test_float_muammosi_decimal_da_yoq():
    # float bilan 0.1 + 0.2 != 0.3, Decimal bilan esa teng.
    assert 0.1 + 0.2 != 0.3
    receipt = Receipt(
        items=[Item(name="a", line_total="0.1"), Item(name="b", line_total="0.2")],
        total="0.3",
    )
    assert receipt.total_matches(tolerance=Decimal("0"))


def test_manfiy_narx_rad_etiladi():
    # LLM xato qilib manfiy narx qaytarsa, Pydantic buni ushlaydi.
    with pytest.raises(ValidationError):
        Item(name="Xato", line_total=-500)


def test_bosh_nom_rad_etiladi():
    with pytest.raises(ValidationError):
        Item(name="", line_total=1000)


@pytest.mark.parametrize(
    "raw, expected",
    [("12 500,00", "12500.00"), ("12'500,00", "12500.00"), ("1,500.00", "1500.00"),
     ("15000 so'm", "15000"), ("1 dona", "1"), ("0.242", "0.242"), ("12,50", "12.50")],
)
def test_yumshoq_parsing(raw, expected):
    assert Item(name="x", quantity=raw, line_total=raw).line_total == Decimal(expected)


def test_bosh_miqdor_bir():
    assert Item(name="x", quantity="", line_total="100").quantity == 1
    assert Item(name="x", quantity=None, line_total="100").quantity == 1
