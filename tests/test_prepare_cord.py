from decimal import Decimal

from check_reader.prepare_cord import convert, parse_amount
from check_reader.schema import Receipt


def test_parse_amount():
    assert parse_amount("Rp. 60.000") == Decimal("60000")
    assert parse_amount("1,500.00") == Decimal("1500.00")
    assert parse_amount("-5.000") == Decimal("5000")
    assert parse_amount("12,50") == Decimal("12.50")
    assert parse_amount("abc") is None


def test_convert_soliq_bilan():
    gt = {"gt_parse": {
        "menu": [{"nm": "NASI GORENG", "cnt": "2", "price": "50.000"}, {"nm": "ES TEH", "cnt": "1", "price": "10.000"}],
        "sub_total": {"subtotal_price": "60.000", "tax_price": "6.000"},
        "total": {"total_price": "66.000"}}}
    r = Receipt.model_validate(convert(gt))
    assert r.extra_charges == 6000 and r.total_matches()


def test_convert_nomuvofiq_tashlanadi():
    gt = {"gt_parse": {"menu": {"nm": "A", "price": "10.000"}, "total": {"total_price": "99.000"}}}
    assert convert(gt) is None


def test_convert_narxli_sub_tashlanadi():
    gt = {"gt_parse": {"menu": [{"nm": "A", "price": "10.000", "sub": {"nm": "cheese", "price": "2.000"}}],
                       "total": {"total_price": "12.000"}}}
    assert convert(gt) is None
