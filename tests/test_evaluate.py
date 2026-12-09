"""Baholash quvurini soxta reader bilan uchidan-uchigacha tekshirish."""

import json
from types import SimpleNamespace

from PIL import Image

from check_reader import evaluate
from check_reader.base import ReadResult
from check_reader.schema import Receipt

LABEL = {"items": [{"name": "Non", "line_total": "4500"}], "total": "4500"}


def test_baholash_va_kesh(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/images").mkdir(parents=True)
    (tmp_path / "data/labels").mkdir(parents=True)
    Image.new("RGB", (50, 50)).save(tmp_path / "data/images/a.png")
    (tmp_path / "data/labels/a.json").write_text(json.dumps(LABEL))

    calls = []

    def fake_make_reader(*args, **kwargs):
        def read(path):
            calls.append(path)
            return ReadResult(Receipt.model_validate(LABEL), "vision", "gemini-3.5-flash", 1.0, 1000, 100)
        return SimpleNamespace(read=read)

    monkeypatch.setattr(evaluate, "make_reader", fake_make_reader)
    monkeypatch.setattr("sys.argv", ["x", "--configs", "vision_full"])
    evaluate.main()
    evaluate.main()  # ikkinchi marta: keshdan o'qiladi

    assert len(calls) == 1
    report = (tmp_path / "results/RESULTS.md").read_text(encoding="utf-8")
    assert "vision_full" in report and "100.0%" in report
