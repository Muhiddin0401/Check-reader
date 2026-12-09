"""
OCR: rasmdan oddiy matn olish (Tesseract yordamida).

Muhim farq: vision LLM uchun rasmni KICHRAYTIRGANDIK (token tejash uchun).
OCR uchun esa aksincha: Tesseract harf balandligi taxminan 30 piksel bo'lganda
eng yaxshi ishlaydi, shuning uchun kichik rasmlarni KATTALASHTIRAMIZ.
Har bir model o'ziga mos "ovqat" talab qiladi.

Oldi ishlov qanday tanlandi? Taxmin bilan emas, o'lchab. CORD'ning 25 ta chekida
"haqiqiy narxlarning qanchasi OCR matnida umuman bor" degan sodda metrikani
hisobladik (bu keyingi LLM bosqichi uchun "shift": OCR o'qimagan raqamni LLM ham
topa olmaydi):

    eski ishlov (1200 px, avtokontrast, sharpen, psm 4)    ~23%
    ishlovsiz, psm 6                                       ~43%
    1800 px + Otsu (global threshold), psm 6               ~39%
    1800 px + adaptiv threshold, psm 6                     ~52%   <- tanlandi

Xulosa: telefon bilan olingan chek rasmida yorug'lik notekis (bir burchak
soyada), shuning uchun bitta global chegara yaramaydi, har bir joyning o'z
atrofiga nisbatan chegarasi (adaptiv) kerak.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image, ImageFilter, ImageOps

# Tesseract'ning til paketlari: o'zbek lotin, o'zbek kirill, rus.
# "+" bilan birlashtirilganda Tesseract har bir so'z uchun eng mosini tanlaydi.
# Ko'p til = biroz sekinroq va ba'zan alifbolar aralashadi (masalan lotin "C" va kirill "С").
# Boshqa to'plam uchun TESSERACT_LANGS bilan o'zgartiriladi (CORD uchun "eng").
DEFAULT_LANGS = "uzb+uzb_cyrl+rus"

# OCR uchun rasmning minimal kengligi (piksel).
MIN_WIDTH = 1800

# Adaptiv threshold parametrlari: har bir piksel atrofidagi (2*R+1)^2 oynaning
# o'rtachasidan C dan ko'proq qora bo'lsa, u "siyoh" hisoblanadi.
ADAPTIVE_RADIUS = 25
ADAPTIVE_C = 10

# Windows'da Tesseract odatda shu yerga o'rnatiladi, lekin PATH'ga qo'shilmaydi.
WINDOWS_DEFAULT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def _configure_tesseract() -> None:
    """Tesseract dasturini topadi: avval TESSERACT_CMD, keyin PATH, keyin Windows standart joyi."""
    custom = os.getenv("TESSERACT_CMD")
    if custom:
        pytesseract.pytesseract.tesseract_cmd = custom
    elif shutil.which("tesseract") is None and WINDOWS_DEFAULT.exists():
        pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_DEFAULT)


def default_langs() -> str:
    return os.getenv("TESSERACT_LANGS") or DEFAULT_LANGS


def adaptive_threshold(img: Image.Image, radius: int = ADAPTIVE_RADIUS, c: int = ADAPTIVE_C) -> Image.Image:
    """
    Har bir pikselni O'Z ATROFI bilan solishtiradi (global emas).
    BoxBlur = atrofdagi o'rtacha yorug'lik. Piksel undan sezilarli qoraroq bo'lsa, qora.
    Soyadagi matn ham, yorug' joydagi matn ham bir xil qora bo'lib chiqadi.
    """
    a = np.asarray(img, dtype=np.int16)
    local_mean = np.asarray(img.filter(ImageFilter.BoxBlur(radius)), dtype=np.int16)
    return Image.fromarray(np.where(a > local_mean - c, 255, 0).astype(np.uint8))


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """
    OCR oldi ishlovi:
      1. Burilishni to'g'rilash (EXIF).
      2. Kulrang (grayscale): rang OCR uchun foydasiz, faqat shovqin.
      3. Kichik rasmni kattalashtirish (LANCZOS: sifatli interpolyatsiya).
      4. Adaptiv threshold: notekis yoritilgan fotoni toza oq-qora qiladi.
    """
    img = ImageOps.exif_transpose(img).convert("L")
    if img.width < MIN_WIDTH:
        scale = MIN_WIDTH / img.width
        img = img.resize((MIN_WIDTH, int(img.height * scale)), Image.LANCZOS)
    return adaptive_threshold(img)


def ocr_image(path: str | Path, langs: str | None = None, preprocess: bool = True) -> str:
    """Rasmdan matn qaytaradi."""
    _configure_tesseract()
    with Image.open(path) as img:
        img = preprocess_for_ocr(img) if preprocess else ImageOps.exif_transpose(img).convert("L")
        # --psm 6: "bitta bir xil matn bloki". Chekda nom va narx bir qatorda turadi;
        # psm 6 butun qatorni chapdan o'ngga o'qiydi, shuning uchun nom va narx
        # bir qatorda qoladi. O'lchovda psm 4 va psm 3 dan yaxshiroq chiqdi.
        return pytesseract.image_to_string(img, lang=langs or default_langs(), config="--psm 6")
