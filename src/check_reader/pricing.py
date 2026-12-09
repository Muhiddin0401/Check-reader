"""
Narxlar: 1 million token uchun AQSh dollarida (Gemini API, pullik "Standard" tarif).

Manba: https://ai.google.dev/gemini-api/docs/pricing (2026-yil oktabr holati).
Narxlar o'zgarib turadi. Natijalar jadvalini chiqarishdan oldin tekshiring.
Bepul tarifda pul to'lanmaydi, lekin "agar pullik bo'lsa qancha turardi"
degan hisob mahsulotni real hayotda ishlatish narxini ko'rsatadi.
"""

PRICES_PER_1M = {
    # model: (kirish, chiqish)
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    # TAXMIN: 3.5-flash narxlar sahifasida ko'rsatilmagan, boshqa 3.x Flash bilan bir xil deb oldik.
    "gemini-3.5-flash": (0.75, 3.75),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "none": (0.0, 0.0),  # ocr_rules: LLM yo'q, faqat kompyuterdagi Tesseract
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES_PER_1M:
        return None
    inp, out = PRICES_PER_1M[model]
    return (input_tokens * inp + output_tokens * out) / 1_000_000
