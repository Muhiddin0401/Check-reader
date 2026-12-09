"""
2-usul: avval OCR (Tesseract, kompyuterda), keyin Gemini faqat MATNni tuzilmaga keltiradi.

Oqim:  rasm -> Tesseract -> oddiy matn -> Gemini (prompt + JSON sxema) -> Receipt
"""

import time
from pathlib import Path

from check_reader.base import ReadResult
from check_reader.gemini_llm import GeminiLLM
from check_reader.ocr import ocr_image
from check_reader.prompts import get_prompt


class OcrGeminiReader:
    def __init__(
        self,
        llm: GeminiLLM | None = None,
        prompt_style: str = "detailed",
        prepare: bool = True,  # OCR oldi ishlovi (kattalashtirish, kontrast)
        self_correct: bool = False,
        ocr_fn=ocr_image,  # dependency injection: testlarda soxta OCR
    ):
        self.llm = llm or GeminiLLM()
        self.prompt = get_prompt("ocr", prompt_style)
        self.prepare = prepare
        self.self_correct = self_correct
        self.ocr_fn = ocr_fn
        self.name = "ocr"

    def read(self, image_path: str | Path) -> ReadResult:
        start = time.perf_counter()
        text = self.ocr_fn(image_path, preprocess=self.prepare)
        ocr_seconds = time.perf_counter() - start

        # Prompt + OCR matni. Matnni aniq chegaralar ichiga olamiz, shunda model
        # qayerda ko'rsatma, qayerda ma'lumot ekanini adashtirmaydi.
        contents = [f"{self.prompt}\n\n<receipt_text>\n{text}\n</receipt_text>"]
        out = self.llm.extract(contents, self_correct=self.self_correct)
        return ReadResult(
            receipt=out.receipt,
            method=self.name,
            model=self.llm.model,
            seconds=round(ocr_seconds + out.usage.seconds, 2),
            input_tokens=out.usage.input_tokens,
            output_tokens=out.usage.output_tokens,
            llm_calls=out.usage.calls,
            corrected=out.corrected,
            ocr_text=text,
        )
