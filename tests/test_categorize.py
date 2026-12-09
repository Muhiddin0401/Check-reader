import json

from fakes import fake_client

from check_reader.categorize import EmbeddingCategorizer, LlmCategorizer
from check_reader.eval_categories import macro_f1
from check_reader.gemini_llm import GeminiLLM


def test_llm_categorizer_indeks_boyicha():
    reply = json.dumps({"items": [{"index": 1, "category": "dairy"}, {"index": 0, "category": "bread"}]})
    client = fake_client([reply])
    cat = LlmCategorizer(GeminiLLM(client=client, model="fake"))
    assert cat.categorize(["Non", "Sut"]) == ["bread", "dairy"]


def test_llm_notogri_kategoriya_other_boladi():
    reply = json.dumps({"items": [{"index": 0, "category": "cars"}]})
    cat = LlmCategorizer(GeminiLLM(client=fake_client([reply]), model="fake"))
    assert cat.categorize(["Non", "Sut"]) == ["other", "other"]


def test_embedding_kesh_va_natija():
    client = fake_client([])
    cat = EmbeddingCategorizer(client=client, cache_path=None, pause=0)
    out = cat.categorize(["Non", "Non"])
    assert len(out) == 2 and out[0] == out[1]
    calls = cat.api_calls
    cat.categorize(["Non"])  # keshdan
    assert cat.api_calls == calls


def test_macro_f1():
    assert macro_f1(["bread", "dairy"], ["bread", "dairy"]) == 1.0
    assert macro_f1(["bread", "dairy"], ["bread", "bread"]) < 1.0
