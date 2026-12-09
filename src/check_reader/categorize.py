"""
Mahsulot nomidan kategoriyani aniqlash: ikki usul.

1) ZERO-SHOT LLM (LlmCategorizer)
   Gemini'ga kategoriyalar ro'yxati va mahsulot nomlarini beramiz, u har biriga
   kategoriya tanlaydi. "Zero-shot" = hech qanday o'qitish misolisiz.
   + Kontekstni tushunadi: "Elmika хлебцы" non mahsuloti ekanini biladi.
   + Qisqartmalar va xatolarni yaxshi tushunadi ("SHERIN KOLBASA FARAH Y").
   - Har safar API chaqiruvi: sekinroq va qimmatroq.
   - Natija biroz tasodifiy bo'lishi mumkin (temperature=0 yordam beradi).

2) EMBEDDING (EmbeddingCategorizer)
   Har bir matn "ma'no vektori"ga aylantiriladi: ma'nosi yaqin matnlarning
   vektorlari ham yaqin. Har bir kategoriya tavsifini va mahsulot nomini vektorga
   aylantirib, eng yaqin (kosinus o'xshashligi eng yuqori) kategoriyani tanlaymiz.
   + Juda arzon va tez; vektorlarni keshlash mumkin (bir xil nom qayta so'ralmaydi).
   + Deterministik: bir xil kirish, bir xil natija.
   - "Tushunish" sayozroq: "tuxum" va "tovuq" yaqin, lekin qaysi kategoriyaga
     tegishli ekanini faqat tavsifdagi so'zlar hal qiladi.
   - Sifati tavsiflar sifatiga bog'liq.

Ikkala usul ham bir xil interfeysga ega: categorize(names) -> list[category_id].
"""

import json
import math
import time
from pathlib import Path

from google.genai import types
from pydantic import BaseModel

from check_reader.categories import CATEGORIES, CATEGORY_IDS
from check_reader.gemini_llm import GeminiLLM, Usage, with_retry

EMBED_MODEL = "gemini-embedding-2"
EMBED_CACHE = Path("results/embedding_cache.json")
# Bepul tarif: daqiqasiga 100 ta embedding (har bir matn alohida hisoblanadi).
# Shuning uchun 20 tadan yuborib, har biridan keyin pauza qilamiz.
EMBED_BATCH = 20
EMBED_PAUSE_S = 15


class _Assignment(BaseModel):
    index: int
    category: str


class _Assignments(BaseModel):
    items: list[_Assignment]


def _category_list_text() -> str:
    return "\n".join(f"- {cid}: {name} (e.g. {desc})" for cid, (name, desc) in CATEGORIES.items())


class LlmCategorizer:
    name = "llm_zero_shot"

    def __init__(self, llm: GeminiLLM | None = None):
        self.llm = llm or GeminiLLM()
        self.usage = Usage()

    def categorize(self, names: list[str]) -> list[str]:
        if not names:
            return []
        # Barcha nomlar BITTA so'rovda yuboriladi (batching): 20 ta mahsulot uchun
        # 20 ta emas, 1 ta chaqiruv. Raqam (index) bilan qaytarish nomni qayta
        # yozishdagi xatolardan saqlaydi.
        numbered = "\n".join(f"{i}. {n}" for i, n in enumerate(names))
        prompt = (
            "Classify each product name from an Uzbekistan shop receipt into exactly one category.\n"
            "Names may be Uzbek (Latin/Cyrillic) or Russian, abbreviated or misspelled.\n\n"
            f"Categories:\n{_category_list_text()}\n\nProducts:\n{numbered}"
        )
        schema = _Assignments.model_json_schema()
        # Kategoriyani faqat ruxsat etilgan qiymatlardan tanlashga majburlaymiz (enum).
        schema["$defs"]["_Assignment"]["properties"]["category"]["enum"] = CATEGORY_IDS
        config = types.GenerateContentConfig(
            response_mime_type="application/json", response_json_schema=schema, temperature=0
        )
        response = self.llm.call_raw([prompt], config, self.usage)
        result = _Assignments.model_validate_json(response.text)

        out = ["other"] * len(names)  # model biror qatorni tashlab ketsa: "other"
        for a in result.items:
            if 0 <= a.index < len(names) and a.category in CATEGORIES:
                out[a.index] = a.category
        return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


class EmbeddingCategorizer:
    name = "embedding"

    def __init__(self, client=None, model: str = EMBED_MODEL, cache_path: Path | None = EMBED_CACHE,
                 pause: float = EMBED_PAUSE_S):
        self.client = client or GeminiLLM().client
        self.pause = pause
        self.model = model
        self.cache_path = cache_path
        self.cache: dict[str, list[float]] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.api_calls = 0
        self._prototypes: dict[str, list[float]] | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for start in range(0, len(missing), EMBED_BATCH):
            if start and self.pause:
                time.sleep(self.pause)  # daqiqalik limitga urilmaslik uchun
            chunk = missing[start : start + EMBED_BATCH]
            # Har bir matn alohida Content: aks holda multimodal model ularni
            # bitta hujjat deb, bitta vektor qaytarishi mumkin.
            contents = [types.Content(parts=[types.Part(text=t)]) for t in chunk]
            resp = with_retry(lambda: self.client.models.embed_content(model=self.model, contents=contents))
            self.api_calls += 1
            if len(resp.embeddings) != len(chunk):
                raise RuntimeError("Embedding soni matnlar soniga teng emas")
            for t, e in zip(chunk, resp.embeddings):
                self.cache[t] = list(e.values)
        if self.cache_path and missing:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
        return [self.cache[t] for t in texts]

    def prototypes(self) -> dict[str, list[float]]:
        if self._prototypes is None:
            texts = [f"{name}: {desc}" for name, desc in CATEGORIES.values()]
            self._prototypes = dict(zip(CATEGORY_IDS, self.embed(texts)))
        return self._prototypes

    def categorize(self, names: list[str]) -> list[str]:
        if not names:
            return []
        protos = self.prototypes()
        out = []
        for vec in self.embed(names):
            out.append(max(protos, key=lambda cid: _cosine(vec, protos[cid])))
        return out
