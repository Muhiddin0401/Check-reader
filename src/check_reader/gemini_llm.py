"""
Gemini bilan ishlashning umumiy qismi: so'rov yuborish, qayta urinish,
tokenlarni hisoblash va self-correction.

Nima uchun alohida fayl? Vision va OCR usullari ikkalasi ham Gemini'ga
murojaat qiladi. Kodni takrorlamaslik uchun (DRY tamoyili) umumiy qismni
shu yerga chiqardik.
"""

import os
import re
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from check_reader.prompts import SELF_CORRECTION_PROMPT
from check_reader.schema import Receipt

DEFAULT_MODEL = "gemini-3.5-flash"

# 429 = limit, 5xx = server xatosi (503 = "model hozir band"): vaqtinchalik,
# qayta urinish mantiqiy. 400/403/404 kabi xatolar kutish bilan tuzalmaydi.
RETRYABLE_CODES = {429, 500, 502, 503, 504}

# Bitta so'rov uchun maksimal kutish (ms). Timeout bo'lmasa, "osilib qolgan"
# bitta so'rov butun baholashni 15+ daqiqa to'xtatib qo'yadi (amalda shunday bo'ldi).
REQUEST_TIMEOUT_MS = 120_000


def is_daily_quota(e: Exception) -> bool:
    """Kunlik limit tugadimi? (bepul tarifda kuniga ~20 so'rov). Buni kutib tuzatib bo'lmaydi."""
    return isinstance(e, errors.APIError) and e.code == 429 and "PerDay" in str(e)


def _is_retryable(e: Exception) -> bool:
    if is_daily_quota(e):
        return False  # ertangacha kutish ma'nosiz: darhol foydalanuvchiga aytamiz
    if isinstance(e, errors.APIError):
        return e.code in RETRYABLE_CODES
    # Tarmoq xatolari (ulanish uzildi, timeout): httpx kutubxonasining xatolari.
    return type(e).__module__.startswith(("httpx", "httpcore")) or isinstance(e, (TimeoutError, ConnectionError))


def _wait_seconds(e: Exception, attempt: int) -> float:
    """Server "N soniyadan keyin qayta urining" desa, shuni hurmat qilamiz; aks holda 2, 4, 8, 16, 32 s."""
    m = re.search(r"retry in ([\d.]+)s", str(e), flags=re.IGNORECASE)
    if m:
        return float(m.group(1)) + 1
    return min(2 ** (attempt + 1), 60)


def with_retry(fn, max_retries: int = 5):
    """fn() ni vaqtinchalik xatolarda exponential backoff bilan qayta chaqiradi."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if not _is_retryable(e) or attempt == max_retries:
                raise
            wait = _wait_seconds(e, attempt)
            print(f"  {type(e).__name__} ({getattr(e, 'code', '')}), {wait:.0f}s kutib qayta urinamiz...", flush=True)
            time.sleep(wait)


@dataclass
class Usage:
    """Bir nechta chaqiruv bo'yicha jamlangan sarf."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0

    def add(self, response, seconds: float) -> None:
        meta = response.usage_metadata
        if meta:
            self.input_tokens += meta.prompt_token_count or 0
            self.output_tokens += meta.candidates_token_count or 0
        self.calls += 1
        self.seconds += seconds


@dataclass
class ExtractionOutcome:
    receipt: Receipt
    usage: Usage = field(default_factory=Usage)
    corrected: bool = False


class GeminiLLM:
    def __init__(self, client=None, model: str | None = None, max_retries: int = 5):
        load_dotenv()
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        # Dependency injection: testlarda soxta client beriladi.
        self.client = client or genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))

    def _config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=Receipt.model_json_schema(),
            temperature=0,
        )

    def call(self, contents: list, usage: Usage):
        """Chek sxemasi bilan bitta so'rov."""
        return self.call_raw(contents, self._config(), usage)

    def call_raw(self, contents: list, config, usage: Usage):
        """Ixtiyoriy konfiguratsiya bilan so'rov (vaqtinchalik xatolarda qayta urinadi)."""

        def once():
            start = time.perf_counter()
            response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
            usage.add(response, time.perf_counter() - start)
            return response

        return with_retry(once, self.max_retries)

    def extract(self, contents: list, self_correct: bool = False) -> ExtractionOutcome:
        """
        Chekni JSON'ga aylantiradi. self_correct=True bo'lsa va summa mos kelmasa,
        modelga xatosini ko'rsatib, ikkinchi marta so'raydi.

        Self-correction g'oyasi: LLM birinchi urinishda qatorni tushirib qoldirishi
        yoki raqamni noto'g'ri o'qishi mumkin. Bizda "tekin tekshiruvchi" bor:
        mahsulotlar yig'indisi JAMI ga teng bo'lishi kerak. Mos kelmasa, modelga
        aniq raqamlarni ko'rsatamiz va qayta tekshirishni so'raymiz.

        Narxi: mos kelmagan cheklarda ikki baravar token va vaqt. Mos kelganlarda
        hech narsa qo'shilmaydi. Shuning uchun bu "faqat kerak bo'lganda to'la" usuli.

        Xavfi: model summani "moslashtirish" uchun raqamni o'ylab topishi mumkin.
        Shuning uchun promptda "chek haqiqatan nomuvofiq bo'lsa, o'zgartirma"
        deymiz va ablation'da natija haqiqatan yaxshilanganini o'lchaymiz.
        """
        usage = Usage()
        first = self.call(contents, usage)
        receipt = Receipt.model_validate_json(first.text)

        if not self_correct or receipt.total_matches():
            return ExtractionOutcome(receipt=receipt, usage=usage)

        feedback = SELF_CORRECTION_PROMPT.format(
            previous_json=first.text,
            items_sum=receipt.items_sum(),
            expected=receipt.expected_total(),
            total=receipt.total,
        )
        # Asl kontent (rasm yoki OCR matni) + modelning birinchi javobi + fikr-mulohaza.
        second = self.call(contents + [feedback], usage)
        corrected = Receipt.model_validate_json(second.text)

        # Tuzatish faqat summa haqiqatan mos kelsa qabul qilinadi. Aks holda birinchi
        # javobni saqlaymiz: yomonlashtirmaslik kafolati.
        if corrected.total_matches():
            return ExtractionOutcome(receipt=corrected, usage=usage, corrected=True)
        return ExtractionOutcome(receipt=receipt, usage=usage)
