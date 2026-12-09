from decimal import Decimal

from check_reader.metrics import aggregate, match_items, normalize, score_receipt
from check_reader.schema import Item, Receipt


def rc(items, total):
    return Receipt(items=[Item(name=n, line_total=Decimal(p)) for n, p in items], total=Decimal(total))


GOLD = rc([("Вода, 1,5 л", "9000"), ("Рис, 1 кг", "22000"), ("Йогурт, 200 г", "16000")], "47000")


def test_normalize():
    assert normalize("Вода,  1,5 л") == "вода 1 5 л"


def test_mukammal_javob():
    s = score_receipt(GOLD, GOLD)
    assert s.perfect
    m = aggregate([s])
    assert m["item_f1"] == 1 and m["strict_f1"] == 1


def test_tartib_va_yozilish_farqi_juftlanadi():
    pred = rc([("Йогурт 200г", "16000"), ("Вода 1,5л", "9000"), ("Рис 1кг", "22000")], "47000")
    assert len(match_items(GOLD, pred)) == 3


def test_tushib_qolgan_va_ortiqcha_qator():
    # Rис tushib qolgan, QQS qatori ortiqcha qo'shilgan, Йогурт narxi xato.
    pred = rc([("Вода, 1,5 л", "9000"), ("Йогурт, 200 г", "1600"), ("QQS 15%", "587")], "47000")
    s = score_receipt(GOLD, pred)
    assert (s.matched, s.price_correct) == (2, 1)
    m = aggregate([s])
    assert round(m["item_precision"], 2) == 0.67  # 2/3
    assert round(m["item_recall"], 2) == 0.67  # 2/3
    assert m["price_accuracy"] == 0.5
    assert not s.perfect and s.total_correct


def test_xato_bolsa_hammasi_nol():
    s = score_receipt(GOLD, None)
    assert aggregate([s])["item_recall"] == 0
