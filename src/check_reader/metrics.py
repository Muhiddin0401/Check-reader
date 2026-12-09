"""
Baholash metrikalari: model chiqargan chekni (prediction) qo'lda belgilangan
"haqiqat" (gold label) bilan solishtirish.

Asosiy muammo: mahsulotlarni qanday juftlash kerak?
    Model "Вода 1,5 л" yozishi mumkin, haqiqatda "Вода, 1,5 л". Tartib ham
    boshqacha bo'lishi mumkin. Shuning uchun nomlarni "taxminiy moslik" (fuzzy
    matching) bilan juftlaymiz: eng o'xshash juftlarni birinchi navbatda
    bog'laymiz (greedy matching), har bir mahsulot faqat bir marta ishlatiladi.

Metrikalar (har biri intervyuda tushuntirish uchun):
    - item precision: model topgan mahsulotlarning qancha qismi haqiqatan bor?
      (past bo'lsa: model ortiqcha qator qo'shyapti, masalan QQS qatorini)
    - item recall: haqiqiy mahsulotlarning qancha qismini model topdi?
      (past bo'lsa: model qatorlarni tushirib qoldiryapti)
    - item F1: ikkalasining garmonik o'rtachasi (bittasi past bo'lsa, F1 ham past).
    - price accuracy: juftlangan mahsulotlarning qanchasida summa aynan to'g'ri.
    - strict F1: nom HAM, summa HAM to'g'ri bo'lgan mahsulotlar bo'yicha F1.
      Bu eng qattiq va eng foydali metrika: foydalanuvchiga aynan shu kerak.
    - total accuracy: chek jamisi to'g'ri o'qilganmi.
    - perfect receipt: barcha mahsulotlar va jami summa xatosiz o'qilgan cheklar ulushi.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from decimal import Decimal

from check_reader.schema import Receipt

# Nom o'xshashligi shu chegaradan yuqori bo'lsa, bitta mahsulot deb hisoblaymiz.
NAME_THRESHOLD = 0.6


def normalize(name: str) -> str:
    """Taqqoslashdan oldin: kichik harf, tinish belgilarini olib tashlash, bo'shliqlarni siqish."""
    name = re.sub(r"[^\w%]+", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def similarity(a: str, b: str) -> float:
    """0..1 oralig'idagi o'xshashlik (difflib: Python standart kutubxonasi)."""
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


@dataclass
class ReceiptScore:
    gold_items: int
    pred_items: int
    matched: int  # nomi bo'yicha juftlanganlar
    price_correct: int  # juftlanganlar ichida summasi ham to'g'ri
    total_correct: bool
    sum_consistent: bool  # model natijasida yig'indi = jami

    @property
    def perfect(self) -> bool:
        return (
            self.total_correct
            and self.price_correct == self.gold_items == self.pred_items
        )


def match_items(gold: Receipt, pred: Receipt) -> list[tuple[int, int, float]]:
    """Greedy juftlash: (gold_index, pred_index, o'xshashlik) ro'yxati."""
    candidates = []
    for i, g in enumerate(gold.items):
        for j, p in enumerate(pred.items):
            s = similarity(g.name, p.name)
            # Summa bir xil bo'lsa, kichik bonus: bir xil nomli ikki mahsulotni
            # (masalan ikki xil "хлебцы Elmika") to'g'ri juftlashga yordam beradi.
            if g.line_total == p.line_total:
                s += 0.05
            if s >= NAME_THRESHOLD:
                candidates.append((s, i, j))
    candidates.sort(reverse=True)

    used_g, used_p, pairs = set(), set(), []
    for s, i, j in candidates:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            pairs.append((i, j, s))
    return pairs


def score_receipt(gold: Receipt, pred: Receipt | None, tol: Decimal = Decimal("1")) -> ReceiptScore:
    if pred is None:  # API xatosi yoki yaroqsiz JSON: hammasi xato deb hisoblanadi
        return ReceiptScore(len(gold.items), 0, 0, 0, False, False)
    pairs = match_items(gold, pred)
    price_ok = sum(
        1 for i, j, _ in pairs if abs(gold.items[i].line_total - pred.items[j].line_total) <= tol
    )
    return ReceiptScore(
        gold_items=len(gold.items),
        pred_items=len(pred.items),
        matched=len(pairs),
        price_correct=price_ok,
        total_correct=abs(gold.total - pred.total) <= tol,
        sum_consistent=pred.total_matches(tol),
    )


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def aggregate(scores: list[ReceiptScore]) -> dict[str, float]:
    """
    Micro-average: barcha cheklardagi mahsulotlarni bitta umumiy hovuzga qo'shib hisoblaymiz.
    (Macro-average har bir chekka teng og'irlik beradi; micro esa ko'p mahsulotli
    cheklarga ko'proq og'irlik beradi, bu "nechta mahsulot to'g'ri o'qildi" savoliga mos.)
    """
    n = len(scores) or 1
    gold = sum(s.gold_items for s in scores)
    pred = sum(s.pred_items for s in scores)
    matched = sum(s.matched for s in scores)
    strict = sum(s.price_correct for s in scores)

    p = matched / pred if pred else 0.0
    r = matched / gold if gold else 0.0
    sp = strict / pred if pred else 0.0
    sr = strict / gold if gold else 0.0
    return {
        "item_precision": p,
        "item_recall": r,
        "item_f1": _f1(p, r),
        "price_accuracy": strict / matched if matched else 0.0,
        "strict_f1": _f1(sp, sr),
        "total_accuracy": sum(s.total_correct for s in scores) / n,
        "sum_consistent": sum(s.sum_consistent for s in scores) / n,
        "perfect_receipt": sum(s.perfect for s in scores) / n,
    }


def ocr_price_recall(gold: Receipt, ocr_text: str) -> tuple[int, int]:
    """
    "OCR shifti": haqiqiy narxlarning nechtasi OCR matnida umuman uchraydi?
    OCR o'qimagan raqamni keyingi bosqich (LLM yoki qoidalar) ham to'g'ri chiqara
    olmaydi (faqat taxmin qilishi mumkin). Shuning uchun bu metrika xatoni ikkiga
    ajratadi: OCR'ning aybi va ajratish (extraction) bosqichining aybi.
    Qaytaradi: (topilganlar, jami).
    """
    digits = re.sub(r"(?<=\d)[.,' ](?=\d{3}\b)", "", ocr_text)  # 17,500 -> 17500
    numbers = {n.lstrip("0") or "0" for n in re.findall(r"\d+", digits)}
    hits = sum(1 for it in gold.items if str(int(it.line_total)) in numbers)
    return hits, len(gold.items)
