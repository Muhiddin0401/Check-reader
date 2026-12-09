"""
Belgilashni tezlashtirish: Gemini birinchi "qoralama"ni yozadi, siz uni tekshirib tuzatasiz.

    uv run python -m check_reader.label

data/images dagi belgisi yo'q har bir rasm uchun data/drafts/<nom>.json yaratiladi.
Keyin Streamlit belgilash sahifasida (app.py -> "Belgilash") yoki matn muharririda
tekshirib, to'g'rilangan faylni data/labels/ ga saqlaysiz.

DIQQAT (intervyu savoli!): "model-assisted labeling" vaqtni tejaydi, lekin xavfi bor.
Inson modelning javobiga "ishonib" xatoni o'tkazib yuborishi mumkin (anchoring bias).
Natijada baholash Gemini'ga nisbatan ozgina "yumshoq" bo'lib qoladi. Shuning uchun
har bir qoralamani rasmga qarab qatorma-qator tekshirish shart.
"""

import json
from pathlib import Path

from check_reader.evaluate import DATA, IMAGE_EXTS
from check_reader.factory import make_reader


def main() -> None:
    drafts = DATA / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    reader = make_reader("vision", "detailed", True, self_correct=True)

    for img in sorted((DATA / "images").iterdir()):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        if (DATA / "labels" / f"{img.stem}.json").exists() or (drafts / f"{img.stem}.json").exists():
            continue
        result = reader.read(img)
        data = json.loads(result.receipt.model_dump_json())
        (drafts / f"{img.stem}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{img.name}: qoralama tayyor ({len(data['items'])} ta mahsulot)")


if __name__ == "__main__":
    main()
