"""
3-usul (bazaviy chiziq): Tesseract + ODDIY QOIDALAR, LLM umuman yo'q.

    rasm -> Tesseract -> matn -> regex qoidalari -> Receipt

Nima uchun kerak? Baholash jadvalida "LLM qancha foyda berdi?" degan savolga
javob berish uchun. Agar oddiy qoidalar ham Gemini darajasida ishlasa, LLM'ga pul
to'lashning ma'nosi yo'q. Agar ancha yomon bo'lsa, farq LLM'ning haqiqiy hissasi.
Bundan tashqari bu usul bepul, internetsiz va tez (faqat OCR vaqti).

Qoidalar (chek qatori odatda "NOM ......... NARX" ko'rinishida):
  1. Qator oxirida son bo'lsa, bu narx; undan oldingi matn mahsulot nomi.
  2. Kalit so'z bo'lsa (TOTAL, JAMI, ИТОГО) bu jami summa.
  3. To'lov/qaytim/soliq qatorlari (CASH, CHANGE, QQS, НДС ...) mahsulot emas.
  4. Soliq/xizmat qatorlari qo'shimcha to'lov, DISC qatorlari chegirma.
"""

import re
import time
from decimal import Decimal
from pathlib import Path

from check_reader.base import ReadResult
from check_reader.ocr import ocr_image
from check_reader.schema import Item, Receipt

# Qator oxiridagi narx: "17,500", "17.500", "12 500,00", "46000". Oldida "Rp" yoki "=" bo'lishi mumkin.
PRICE_AT_END = re.compile(r"(?P<num>\d{1,3}(?:[.,' ]\d{3})+(?:[.,]\d{2})?|\d+(?:[.,]\d{1,2})?)\s*[-=]?\s*\W{0,2}$")
# Qator boshidagi miqdor: "1 ", "2x ", "1 X ".
LEADING_QTY = re.compile(r"^\s*(?P<qty>\d{1,2})\s*[xX*]?\s+(?=\D)")

TOTAL_WORDS = re.compile(r"\b(grand\s*total|total|jami|жами|итого|jumlah|to.?lovga|тўловга)\b", re.I)
SUBTOTAL_WORDS = re.compile(r"\b(sub\s*-?\s*total|subtotal|sub\s*ttl)\b", re.I)
EXTRA_WORDS = re.compile(r"\b(tax|ppn|pb1|service|svc|srv|serv)\b", re.I)
DISCOUNT_WORDS = re.compile(r"\b(disc|discount|diskon|chegirma|скидка)\b", re.I)
# To'lov va boshqa "mahsulot emas" qatorlar: bularni butunlay o'tkazib yuboramiz.
SKIP_WORDS = re.compile(
    r"\b(cash|change|kembali|tunai|card|debit|credit|kartu|naqd|plastik|qaytim|qqs|ққс|ндс|"
    r"наличные|сдача|терминал|items?|qty|kembalian|rounding|round|bayar|payment|paid)\b",
    re.I,
)


def parse_amount(s: str) -> Decimal:
    """Chekdagi sonni Decimal'ga: "17,500" -> 17500, "12 500,00" -> 12500.00, "46.000" -> 46000."""
    s = s.replace("'", "").replace(" ", "")
    # Oxirida ajratgich + 2 ta raqam (",50") bo'lsa, bu o'nlik qism.
    # Aks holda (".000") barcha nuqta/vergullar minglik ajratgich.
    m = re.fullmatch(r"(.+)[.,](\d{2})", s)
    if m:
        return Decimal(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    return Decimal(re.sub(r"[.,]", "", s))


def parse_text(text: str) -> Receipt:
    items: list[Item] = []
    total = subtotal = None
    extra = discount = Decimal("0")

    for raw in text.splitlines():
        line = raw.strip()
        m = PRICE_AT_END.search(line)
        if not m:
            continue
        label = line[: m.start()].strip(" .:-=")
        amount = parse_amount(m.group("num"))

        if SUBTOTAL_WORDS.search(label):
            subtotal = amount
        elif TOTAL_WORDS.search(label):
            total = total or amount  # birinchi TOTAL: keyingilari ko'pincha to'lov/qaytim bilan aralashadi
        elif DISCOUNT_WORDS.search(label):
            discount += amount
        elif EXTRA_WORDS.search(label):
            extra += amount
        elif SKIP_WORDS.search(label) or total is not None:
            continue  # TOTAL dan keyingi qatorlar: to'lov, qaytim, reklama
        else:
            qty = Decimal("1")
            q = LEADING_QTY.match(label)
            if q:
                qty, label = Decimal(q.group("qty")), label[q.end():]
            # Nomda kamida 2 ta harf bo'lishi kerak: aks holda bu OCR "axlati" (masalan "~ 3")
            if len(re.findall(r"[^\W\d_]", label)) >= 2 and qty > 0:
                items.append(Item(name=label, quantity=qty, line_total=amount))

    if total is None:
        # Jami qatori topilmadi. Mahsulotlar yig'indisini "jami" deb yozish xavfli:
        # unda summa tekshiruvi har doim "mos" chiqadi va axlat natija ham to'g'ri
        # ko'rinadi. Shuning uchun 0 qoldiramiz: bu "jami o'qilmadi" degani.
        total = subtotal + extra - discount if subtotal is not None else Decimal("0")
    return Receipt(
        items=items,
        total=total,
        extra_charges=extra or None,
        discount=discount or None,
    )


class OcrRulesReader:
    """Tesseract + qoidalar. Reader interfeysiga mos (Strategy naqshi)."""

    def __init__(self, prepare: bool = True, ocr_fn=ocr_image):
        self.prepare = prepare
        self.ocr_fn = ocr_fn
        self.name = "ocr_rules"

    def read(self, image_path: str | Path) -> ReadResult:
        start = time.perf_counter()
        text = self.ocr_fn(image_path, preprocess=self.prepare)
        receipt = parse_text(text)
        return ReadResult(
            receipt=receipt,
            method=self.name,
            model="none",
            seconds=round(time.perf_counter() - start, 2),
            input_tokens=0,
            output_tokens=0,
            llm_calls=0,
            ocr_text=text,
        )
