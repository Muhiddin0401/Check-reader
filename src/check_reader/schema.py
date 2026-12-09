"""
Ma'lumot sxemasi: chek va undagi mahsulotlar qanday ko'rinishda saqlanishi.

Nima uchun sxema kerak?
    LLM matn qaytaradi. Biz undan JSON so'raymiz, lekin model ba'zan maydonni
    unutadi, narxni matn qilib yozadi yoki umuman boshqa narsa qaytaradi.
    Pydantic modeli "shartnoma" vazifasini bajaradi: JSON shu shaklga mos
    kelmasa, darhol aniq xato beradi. Shunda xatolar jim o'tib ketmaydi.

Nima uchun pul uchun `Decimal`, `float` emas?
    float ikkilik sanoq tizimida saqlanadi va o'nlik kasrlarni aniq ifodalay
    olmaydi: Python'da 0.1 + 0.2 == 0.30000000000000004. Pul hisobida bu
    "summa mos kelmadi" degan yolg'on xatoga olib keladi. Decimal esa
    o'nlik sonlarni aynan yozilganidek saqlaydi.
"""

import re
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, WithJsonSchema, field_validator


def parse_number(value: Any) -> Any:
    """
    LLM qaytargan "deyarli son" matnlarni tozalaydi (yumshoq parsing).

    Prompt "faqat raqam va nuqta" desa ham, model ba'zan "12 500,00", "1 dona"
    yoki "15000 so'm" qaytaradi. Bitta shunday qator butun chekni yaroqsiz qilmasligi
    uchun, aniq ma'noli holatlarni shu yerda to'g'rilaymiz:
        "12 500,00" -> "12500.00",  "1,500.00" -> "1500.00",  "1 dona" -> "1"
    Nuqtaga tegmaymiz: "0.242" (kg) ham, "60.000" ham bo'lishi mumkin, ma'nosini
    faqat kontekst hal qiladi, shuning uchun bu qoida promptda.
    Raqam umuman yo'q bo'lsa, qiymat o'zgartirilmaydi va Pydantic xato beradi.
    """
    if not isinstance(value, str):
        return value
    s = re.sub(r"[\s'’`]", "", value)  # bo'sh joy va apostrof: minglik ajratgich
    m = re.search(r"-?\d[\d.,]*", s)
    if not m:
        return value
    num = m.group().rstrip(".,")
    if "," in num and "." in num:
        num = num.replace(",", "")  # 1,500.00
    elif "," in num:
        head, _, tail = num.rpartition(",")
        # 12,50 -> o'nlik vergul; 1,500 -> minglik ajratgich
        num = f"{head.replace(',', '')}.{tail}" if len(tail) <= 2 else num.replace(",", "")
    return num

# Money: pul summasi uchun maxsus tur.
#   Python ichida u oddiy Decimal. Lekin LLM'ga beriladigan JSON sxemada biz uni
#   "string" deb e'lon qilamiz (masalan "12500.00").
#   Nima uchun? JSON'dagi oddiy son (number) ko'p dasturlarda float bo'lib
#   o'qiladi va biz qochmoqchi bo'lgan aniqlik muammosi qaytib keladi.
#   Matn ko'rinishidagi son esa Decimal'ga aynan yozilganidek o'tadi.
Money = Annotated[
    Decimal,
    BeforeValidator(parse_number),
    WithJsonSchema(
        {
            "type": "string",
            "description": "Son, faqat raqamlar va nuqta, masalan 12500.00 (bo'sh joy va vergulsiz)",
        }
    ),
]


class Item(BaseModel):
    """Chekdagi bitta qator (bitta mahsulot)."""

    # Chekda qanday yozilgan bo'lsa, shunday saqlaymiz (masalan "Non Obi 500g"
    # yoki "Молоко 3.2% 1л"). Tozalash/tarjima keyingi bosqichlarda bo'ladi.
    name: str = Field(min_length=1, description="Mahsulot nomi, chekdagidek")

    # Miqdor kasr bo'lishi mumkin (masalan 0.750 kg pomidor), shuning uchun Decimal.
    quantity: Money = Field(default=Decimal("1"), gt=0, description="Miqdori")

    @field_validator("quantity", mode="before")
    @classmethod
    def _empty_quantity_is_one(cls, v):
        # Model miqdorni bo'sh yoki null qaytarsa, 1 deb hisoblaymiz.
        return "1" if v in (None, "") else v

    # Birlik narxi har doim ham chekda yozilmaydi, shuning uchun ixtiyoriy (None bo'lishi mumkin).
    unit_price: Money | None = Field(default=None, ge=0, description="Bir dona/kg narxi")

    # Qatorning yakuniy summasi: biz aynan shuni chek jamisi bilan solishtiramiz.
    line_total: Money = Field(ge=0, description="Shu qator uchun to'langan summa")


class Receipt(BaseModel):
    """Butun chek: do'kon, sana, mahsulotlar ro'yxati va jami summa."""

    store_name: str | None = Field(default=None, description="Do'kon nomi")
    date: str | None = Field(default=None, description="Chek sanasi, chekdagidek")
    currency: str = Field(default="UZS", description="Valyuta kodi")
    items: list[Item] = Field(default_factory=list)
    # Mahsulot narxlariga QO'SHIMCHA ravishda qo'shiladigan soliq/xizmat haqi
    # (masalan restoranda "service 10%"). Narx ichiga kirgan QQS bu yerga yozilmaydi.
    extra_charges: Money | None = Field(default=None, ge=0, description="Narxlarga qo'shimcha soliq/xizmat haqi")
    # Butun chekka berilgan chegirma (musbat son sifatida).
    discount: Money | None = Field(default=None, ge=0, description="Umumiy chegirma")
    total: Money = Field(ge=0, description="Chek oxiridagi JAMI summa")

    def items_sum(self) -> Decimal:
        """Barcha qatorlar summasini hisoblaydi."""
        return sum((item.line_total for item in self.items), start=Decimal("0"))

    def expected_total(self) -> Decimal:
        """Mahsulotlar + qo'shimcha to'lovlar - chegirma: JAMI shunga teng bo'lishi kerak."""
        return self.items_sum() + (self.extra_charges or 0) - (self.discount or 0)

    def total_matches(self, tolerance: Decimal = Decimal("1")) -> bool:
        """
        Mahsulotlar summasi chek jamisiga teng-mi?

        Nima uchun bu xato chiqarmaydi (ValueError), faqat True/False qaytaradi?
            Agar mos kelmaganda xato chiqarsak, butun chek yo'qoladi va biz
            qaysi mahsulotlar to'g'ri o'qilganini ko'ra olmaymiz. Bundan
            tashqari, chegirmalar yoki yaxlitlash sababli haqiqiy cheklarda ham
            ba'zan farq bo'ladi. Shuning uchun biz buni "signal" sifatida
            ishlatamiz: baholashda o'lchaymiz, demoda ogohlantirish ko'rsatamiz.

        tolerance: yaxlitlash uchun ruxsat etilgan farq (standart 1 so'm).
        """
        return abs(self.expected_total() - self.total) <= tolerance
