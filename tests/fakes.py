"""Testlar uchun soxta (fake) Gemini client. Internet va API kalit kerak emas."""

from types import SimpleNamespace


def response(text: str, inp: int = 1000, out: int = 100):
    usage = SimpleNamespace(prompt_token_count=inp, candidates_token_count=out)
    return SimpleNamespace(text=text, usage_metadata=usage)


class FakeModels:
    """client.models ni taqlid qiladi. `replies` navbat bilan qaytariladi;
    agar element Exception bo'lsa, u "tashlanadi"."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []  # har bir chaqiruvning contents'i saqlanadi

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if not isinstance(reply, str) else response(reply)

    def embed_content(self, model, contents, config=None):
        # Har bir matn uchun oddiy "embedding": harflar soniga bog'liq vektor.
        texts = [c if isinstance(c, str) else c.parts[0].text for c in contents]
        vecs = [SimpleNamespace(values=_toy_vector(t)) for t in texts]
        return SimpleNamespace(embeddings=vecs)


def _toy_vector(text: str):
    text = text.lower()
    return [text.count(ch) + 0.01 for ch in "aeiouнмлкс"]


def fake_client(replies):
    return SimpleNamespace(models=FakeModels(replies))
