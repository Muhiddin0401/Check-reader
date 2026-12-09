"""
Konfiguratsiyadan reader yaratish. CLI, baholash va demo shu yerdan foydalanadi,
shunda "qaysi sozlamalar bilan" degan savol bitta joyda hal bo'ladi.
"""

from check_reader.gemini_llm import GeminiLLM
from check_reader.ocr_gemini import OcrGeminiReader
from check_reader.rules_parser import OcrRulesReader
from check_reader.vision_gemini import GeminiVisionReader


def make_reader(
    method: str = "vision",
    prompt_style: str = "detailed",
    prepare: bool = True,
    self_correct: bool = False,
    llm: GeminiLLM | None = None,
):
    if method == "ocr_rules":  # LLM'siz bazaviy chiziq: Gemini client ham yaratilmaydi
        return OcrRulesReader(prepare)
    llm = llm or GeminiLLM()
    if method == "vision":
        return GeminiVisionReader(llm, prompt_style, prepare, self_correct)
    if method == "ocr":
        return OcrGeminiReader(llm, prompt_style, prepare, self_correct)
    raise ValueError(f"Noma'lum usul: {method} (vision, ocr yoki ocr_rules bo'lishi kerak)")
