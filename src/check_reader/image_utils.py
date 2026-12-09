"""
Rasmni LLM'ga yuborishdan oldin tayyorlash.

Nima uchun kichraytiramiz?
    Telefon rasmi 4000x3000 piksel va 5-10 MB bo'lishi mumkin. Vision modellar
    rasmni "token"larga bo'lib o'qiydi: katta rasm ko'proq token, demak
    sekinroq va qimmatroq. Chek matnini o'qish uchun ~1600 piksel yetarli.
    Bu "aniqlik va narx" o'rtasidagi kelishuv: 4-qadamda o'lchab tekshiramiz.
"""

import io
from pathlib import Path

from PIL import Image, ImageOps

# Rasmning eng uzun tomoni shu qiymatdan oshmaydi.
MAX_SIDE = 1600


def prepare_image(path: str | Path, max_side: int = MAX_SIDE) -> bytes:
    """Rasmni ochadi, to'g'rilaydi, kichraytiradi va JPEG baytlar sifatida qaytaradi."""
    with Image.open(path) as img:
        # Telefon rasmni ba'zan "yonboshlab" saqlaydi va burilish burchagini
        # EXIF metama'lumotiga yozadi. exif_transpose rasmni haqiqatan ham buradi,
        # aks holda model chekni yonboshlagan holda ko'radi.
        img = ImageOps.exif_transpose(img)

        # PNG'da shaffoflik (RGBA) yoki palitra (P) bo'lishi mumkin, JPEG esa
        # faqat RGB'ni qo'llaydi.
        img = img.convert("RGB")

        # thumbnail() proporsiyani saqlagan holda kichraytiradi va rasm allaqachon
        # kichik bo'lsa, uni kattalashtirmaydi.
        img.thumbnail((max_side, max_side))

        buffer = io.BytesIO()
        # quality=90: matn chegaralari xira bo'lmasligi uchun yuqori sifat.
        img.save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()
