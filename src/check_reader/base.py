"""
Barcha "o'quvchi"lar (reader) uchun umumiy narsalar.

Strategy dizayn naqshi: vision va OCR usullari ichkarida butunlay boshqacha
ishlaydi, lekin tashqaridan ikkalasi ham bir xil ko'rinadi:
    reader.read(rasm_yo'li) -> ReadResult
Shuning uchun baholash kodi, Streamlit demo va CLI qaysi usul ishlatilayotganini
bilishi shart emas. Yangi usul qo'shish = shu interfeysni bajaradigan yangi klass.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from check_reader.schema import Receipt


@dataclass
class ReadResult:
    """Bitta chekni o'qish natijasi va uning "narxi"."""

    receipt: Receipt
    method: str  # masalan "vision" yoki "ocr"
    model: str
    seconds: float  # umumiy vaqt (OCR + barcha LLM chaqiruvlari)
    input_tokens: int  # barcha chaqiruvlar bo'yicha yig'indi
    output_tokens: int
    llm_calls: int = 1  # self-correction bo'lsa 2 bo'ladi
    corrected: bool = False  # self-correction natijani o'zgartirdimi
    ocr_text: str | None = None  # faqat OCR usulida: debug uchun


class Reader(Protocol):
    """Har qanday o'quvchi shu metodga ega bo'lishi kerak (duck typing)."""

    name: str

    def read(self, image_path: str | Path) -> ReadResult: ...
