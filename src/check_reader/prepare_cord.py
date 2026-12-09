"""
CORD (Consolidated Receipt Dataset) dan baholash to'plami tayyorlash.

    uv run --group eval python -m check_reader.prepare_cord --n 50

CORD: Indoneziyadagi do'kon/restoran cheklari, 1000 ta, har biri qo'lda belgilangan.
Manba: https://huggingface.co/datasets/naver-clova-ix/cord-v2 (litsenziya CC-BY-4.0).

Nima uchun ochiq dataset? Hozircha o'zbek cheklari kam. Ochiq dataset bilan:
  + belgilash tayyor va mustaqil (bizning modelimiz yozmagan: anchoring bias yo'q);
  + natijalarni boshqalar ham takrorlay oladi (reproducibility).
  - lekin til va format boshqacha: natija o'zbek cheklariga to'g'ridan-to'g'ri o'tmaydi.

Biz faqat "test" bo'limidan va faqat "toza" cheklarni olamiz:
  - har bir mahsulotda nom va narx bor;
  - narxli "sub" (qo'shimcha topping va h.k.) qatorlari yo'q (ularni mahsulot
    deb hisoblash-hisoblamaslik noaniq, belgilash bir ma'noli bo'lishi uchun);
  - mahsulotlar + soliq/xizmat - chegirma = JAMI (belgining o'zi to'g'ri ekanini tekshiramiz).
Bu tanlov to'plamni biroz "osonroq" qiladi: README'da buni ochiq yozamiz.

Rasmlar data/cord/ ga yuklanadi va GitHub'ga yuklanmaydi (.gitignore): datasetni
qayta tarqatish o'rniga, shu skript orqali har kim o'zi yuklab oladi.
"""

import argparse
import io
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

OUT = Path("data/cord")


def parse_amount(text) -> Decimal | None:
    """'Rp. 60.000' -> 60000, '1,500.00' -> 1500.00, '-5.000' -> 5000 (ishorasiz)."""
    if text is None:
        return None
    s = re.sub(r"[^\d.,]", "", str(text))
    if not s or not re.search(r"\d", s):
        return None
    # Oxirida 1-2 xonali kasr bo'lsa (masalan ",50" yoki ".00"): o'nlik ajratgich.
    m = re.match(r"^(.*?)[.,](\d{1,2})$", s)
    try:
        if m and re.search(r"\d", m.group(1)):
            return Decimal(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
        return Decimal(re.sub(r"[.,]", "", s))
    except InvalidOperation:
        return None


def parse_count(text) -> Decimal:
    m = re.search(r"\d+(?:[.,]\d+)?", str(text or ""))
    return Decimal(m.group().replace(",", ".")) if m and Decimal(m.group().replace(",", ".")) > 0 else Decimal("1")


def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def convert(gt: dict) -> dict | None:
    """CORD belgisini bizning Receipt formatiga o'tkazadi. Toza bo'lmasa None."""
    parse = gt.get("gt_parse", {})
    items = []
    for m in as_list(parse.get("menu")):
        name, price = m.get("nm"), parse_amount(m.get("price"))
        if not isinstance(name, str) or price is None:
            return None
        if any(parse_amount(s.get("price")) for s in as_list(m.get("sub")) if isinstance(s, dict)):
            return None
        unit = parse_amount(m.get("unitprice"))
        items.append({"name": name, "quantity": str(parse_count(m.get("cnt"))),
                      "unit_price": str(unit) if unit else None, "line_total": str(price)})

    total_block = parse.get("total") or {}
    total = parse_amount(total_block.get("total_price")) if isinstance(total_block, dict) else None
    if not items or total is None:
        return None

    sub = parse.get("sub_total") or {}
    sub = sub if isinstance(sub, dict) else {}
    extra = sum((parse_amount(sub.get(k)) or Decimal(0)) for k in ("tax_price", "service_price"))
    discount = parse_amount(sub.get("discount_price")) or Decimal(0)

    receipt = {"store_name": None, "date": None, "currency": "IDR", "items": items,
               "extra_charges": str(extra) if extra else None,
               "discount": str(discount) if discount else None, "total": str(total)}

    items_sum = sum(Decimal(i["line_total"]) for i in items)
    if abs(items_sum + extra - discount - total) > 1:
        return None  # belgining o'zi nomuvofiq: tashlaymiz
    return receipt


def main() -> None:
    from huggingface_hub import snapshot_download  # faqat shu skriptga kerak
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="Nechta chek olinadi")
    args = parser.parse_args()

    root = snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", allow_patterns=["data/test-*"])
    files = sorted(Path(root, "data").glob("test-*.parquet"))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    kept = skipped = 0
    for f in files:
        table = pq.read_table(f).to_pylist()
        for idx, row in enumerate(table):
            if kept >= args.n:
                break
            receipt = convert(json.loads(row["ground_truth"]))
            if receipt is None:
                skipped += 1
                continue
            name = f"cord_test_{idx:03d}"
            image = row["image"]["bytes"]
            # Rasm formati aniqlanadi (odatda JPEG yoki PNG).
            ext = ".png" if image[:4] == b"\x89PNG" else ".jpg"
            (OUT / "images" / f"{name}{ext}").write_bytes(image)
            (OUT / "labels" / f"{name}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
            kept += 1
    print(f"Tayyor: {kept} ta chek data/cord ga yozildi, {skipped} ta nomuvofiq/murakkab chek tashlandi.")


if __name__ == "__main__":
    main()
