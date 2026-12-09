"""
LLM uchun ko'rsatmalar (promptlar).

Promptlar alohida faylda: ularni o'zgartirib, natijani baholash orqali
solishtirish oson ("prompt versiyalash").

Ablation uchun ikki uslub bor:
  - "plain": eng oddiy, bir qatorli so'rov (bazaviy daraja).
  - "detailed": O'zbekiston cheklari uchun yozilgan qoidalar (bizning hissamiz).
Baholashda ikkalasini solishtirib, qoidalar haqiqatan foyda berganini isbotlaymiz.

Promptlar ingliz tilida: modellar inglizcha ko'rsatmaga eng barqaror amal qiladi.
"""

PLAIN_PROMPT = "Extract the purchased products, their prices and the receipt total as JSON."

RULES = """\
The receipt may be in Uzbek (Latin or Cyrillic script), Russian or another language.

Extract every purchased product line into the JSON schema.

Rules:
1. `name`: copy the product name exactly as printed. Do not translate or fix spelling.
2. Numbers: output as plain strings with digits and a dot only, e.g. "12500.00".
   Receipts use spaces or apostrophes as thousands separators and a comma as the
   decimal separator: "12 500,00" and "12'500,00" both mean "12500.00".
   In currencies without cents (UZS, IDR) a dot before exactly three digits is a
   thousands separator: "60.000" means "60000".
3. `line_total`: the amount paid for that line (usually the right-most number).
   If a line shows "14500*0.242 =3509", quantity is "0.242", unit_price is "14500",
   line_total is "3509".
4. These are NOT products, never output them as items:
   VAT/tax lines (QQS, ҚҚС, НДС, "sh.zh."), barcodes, discounts, loyalty points,
   payment lines (cash/card/naqd/plastik/наличные/терминал), change (qaytim/сдача).
5. `total`: the final amount to pay (JAMI, ЖАМИ, ИТОГО, Сумма, TOTAL). Not the VAT total.
   `extra_charges`: tax or service charges ADDED on top of item prices (total is larger
   than the items). VAT already included in prices (QQS, ҚҚС, НДС) is NOT an extra charge.
   `discount`: a discount applied to the whole receipt, as a positive number.
6. `date`: as printed. `store_name`: the shop or company name at the top, if visible.
7. If a value is unreadable, use null for optional fields. Never invent numbers.
"""

VISION_PROMPT = "You are reading a photo of a shopping receipt from Uzbekistan.\n" + RULES

OCR_PROMPT = (
    "You are given text produced by OCR from a shopping receipt from Uzbekistan.\n"
    "OCR makes mistakes: letters and digits get confused (O/0, l/1, З/3, б/6), "
    "spaces appear inside numbers, columns may be merged or split across lines. "
    "Use the arithmetic on the receipt (quantity x price = line total, sum of lines = total) "
    "to decide what the correct digits are.\n" + RULES
)

SELF_CORRECTION_PROMPT = """\
Your previous answer was:
{previous_json}

Check failed: items sum ({items_sum}) + extra_charges - discount = {expected}, but total is {total}.
Look at the receipt again carefully. Common causes: a missed product line, a misread
digit, a VAT/payment line counted as a product, or the wrong number chosen as total.
Return the corrected JSON. If the receipt itself is genuinely inconsistent, return the
same values as before. Never invent products or numbers just to make the sum match.
"""


def get_prompt(method: str, style: str) -> str:
    if style == "plain":
        return PLAIN_PROMPT
    if style != "detailed":
        raise ValueError(f"Noma'lum prompt uslubi: {style}")
    return VISION_PROMPT if method == "vision" else OCR_PROMPT
