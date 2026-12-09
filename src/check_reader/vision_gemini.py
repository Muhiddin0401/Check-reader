"""
1-usul: chek rasmini to'g'ridan-to'g'ri Gemini vision modeliga berish.

Oqim:  rasm -> (kichraytirish) -> Gemini (prompt + JSON sxema) -> Receipt
"""

import mimetypes
from pathlib import Path

from google.genai import types

from check_reader.base import ReadResult
from check_reader.gemini_llm import GeminiLLM
from check_reader.image_utils import prepare_image
from check_reader.prompts import get_prompt


class GeminiVisionReader:
    def __init__(
        self,
        llm: GeminiLLM | None = None,
        prompt_style: str = "detailed",  # "plain" | "detailed" (ablation uchun)
        prepare: bool = True,  # rasmni kichraytirish (ablation uchun)
        self_correct: bool = False,
    ):
        self.llm = llm or GeminiLLM()
        self.prompt = get_prompt("vision", prompt_style)
        self.prepare = prepare
        self.self_correct = self_correct
        self.name = "vision"

    def _image_part(self, image_path) -> types.Part:
        if self.prepare:
            return types.Part.from_bytes(data=prepare_image(image_path), mime_type="image/jpeg")
        # Ablation uchun: rasm hech qanday ishlovsiz, asl holida yuboriladi.
        mime = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
        return types.Part.from_bytes(data=Path(image_path).read_bytes(), mime_type=mime)

    def read(self, image_path: str | Path) -> ReadResult:
        contents = [self._image_part(image_path), self.prompt]
        out = self.llm.extract(contents, self_correct=self.self_correct)
        return ReadResult(
            receipt=out.receipt,
            method=self.name,
            model=self.llm.model,
            seconds=round(out.usage.seconds, 2),
            input_tokens=out.usage.input_tokens,
            output_tokens=out.usage.output_tokens,
            llm_calls=out.usage.calls,
            corrected=out.corrected,
        )


# 2-qadamdagi nom bilan ham ishlayversin (orqaga moslik).
GeminiReader = GeminiVisionReader
