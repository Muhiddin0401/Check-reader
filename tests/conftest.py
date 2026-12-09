import sys
from pathlib import Path

import pytest
from PIL import Image

# tests/fakes.py ni import qilish uchun.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "chek.png"
    Image.new("RGB", (100, 200), "white").save(path)
    return path


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    # Qayta urinishlarda testlar kutib o'tirmasin.
    monkeypatch.setattr("check_reader.gemini_llm.time.sleep", lambda s: None)
    monkeypatch.setattr("check_reader.categorize.time.sleep", lambda s: None)
