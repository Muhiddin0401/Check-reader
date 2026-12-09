"""
Baholash va ablation.

    uv run python -m check_reader.evaluate                      # barcha konfiguratsiyalar
    uv run python -m check_reader.evaluate --configs vision_full ocr_full
    uv run python -m check_reader.evaluate --limit 10 --rpm 8   # sekinlashtirib, 10 ta chek
    uv run python -m check_reader.evaluate --data data/cord      # CORD to'plami

Ma'lumotlar:
    data/images/<nom>.jpg|png   - chek rasmlari
    data/labels/<nom>.json      - qo'lda tekshirilgan to'g'ri javob (Receipt formatida)

Natijalar:
    results/predictions/<config>/<nom>.json - har bir javob (kesh)
    results/metrics.csv va results/RESULTS.md - jadval

Kesh nima uchun? Bepul tarifda kunlik limit bor. Har bir javob diskka yoziladi;
skript qayta ishga tushsa, tayyor javoblar qayta so'ralmaydi. Bugun 100 ta,
ertaga qolganini davom ettirish mumkin. Bu "idempotent" ishlash deyiladi.

ABLATION nima? Tizimga qo'shgan har bir yaxshilanishni (prompt, rasm ishlovi,
self-correction) birma-bir yoqib, har birining hissasini alohida o'lchash.
Intervyuda "promptingiz haqiqatan foyda berdimi?" savoliga raqam bilan javob beradi.
"""

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from check_reader.factory import make_reader
from check_reader.metrics import aggregate, ocr_price_recall, score_receipt
from check_reader.pricing import cost_usd
from check_reader.schema import Receipt

DATA = Path("data")  # standart to'plam (label.py ham shuni ishlatadi)
RESULTS = Path("results")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Config:
    name: str
    method: str
    prompt_style: str
    prepare: bool
    self_correct: bool
    description: str


# Ablation zinapoyasi: har bir qatorda bitta narsa qo'shiladi.
CONFIGS = [
    Config("ocr_rules", "ocr_rules", "-", True, False, "Tesseract + regex qoidalari (LLM yo'q)"),
    Config("vision_plain", "vision", "plain", False, False, "Vision: oddiy prompt, ishlovsiz rasm"),
    Config("vision_prompt", "vision", "detailed", False, False, "+ bizning prompt"),
    Config("vision_prep", "vision", "detailed", True, False, "+ rasmni kichraytirish"),
    Config("vision_full", "vision", "detailed", True, True, "+ self-correction"),
    Config("ocr_plain", "ocr", "plain", False, False, "OCR+LLM: oddiy prompt, ishlovsiz rasm"),
    Config("ocr_prompt", "ocr", "detailed", False, False, "+ bizning prompt"),
    Config("ocr_prep", "ocr", "detailed", True, False, "+ OCR oldi ishlovi"),
    Config("ocr_full", "ocr", "detailed", True, True, "+ self-correction"),
]


def load_dataset(data_dir: Path = DATA, limit: int | None = None) -> list[tuple[Path, Receipt]]:
    """Faqat belgisi (label) bor rasmlar olinadi."""
    pairs, seen = [], set()
    for img in sorted((data_dir / "images").iterdir()):
        label = data_dir / "labels" / f"{img.stem}.json"
        # Bir chekning ikki nusxasi (a.jpg va a.png) bo'lsa, faqat bittasi olinadi,
        # aks holda o'sha chek natijada ikki marta hisoblanadi.
        if img.suffix.lower() in IMAGE_EXTS and label.exists() and img.stem not in seen:
            seen.add(img.stem)
            pairs.append((img, Receipt.model_validate_json(label.read_text(encoding="utf-8"))))
    return pairs[:limit] if limit else pairs


def predict(cfg: Config, dataset, rpm: int, results_dir: Path) -> list[dict]:
    """Har bir chek uchun javob oladi (keshdan yoki API'dan)."""
    out_dir = results_dir / "predictions" / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = None  # kerak bo'lgandagina yaratiladi (kesh to'liq bo'lsa API kerak emas)
    records = []

    for img, _ in dataset:
        cache = out_dir / f"{img.stem}.json"
        if cache.exists():
            records.append(json.loads(cache.read_text(encoding="utf-8")))
            continue

        reader = reader or make_reader(cfg.method, cfg.prompt_style, cfg.prepare, cfg.self_correct)
        try:
            r = reader.read(img)
            rec = {
                "receipt": json.loads(r.receipt.model_dump_json()),
                "model": r.model,
                "seconds": r.seconds,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "llm_calls": r.llm_calls,
                "corrected": r.corrected,
                "ocr_text": r.ocr_text,  # OCR usullarida: "OCR shifti" metrikasi uchun
                "error": None,
            }
        except Exception as e:  # xato ham natija: u ham hisobga olinishi kerak
            rec = {"receipt": None, "error": f"{type(e).__name__}: {e}"}
            print(f"  ⚠️ {img.name}: {rec['error'][:200]}", flush=True)
        # Xatolarni keshlamaymiz: keyingi ishga tushirishda qayta urinib ko'riladi.
        if rec["error"] is None:
            cache.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(rec)
        if rec["error"] is None:
            print(f"  {cfg.name}: {img.name} ✓", flush=True)
        if rpm and cfg.method != "ocr_rules":  # LLM'siz usulga API limiti tegishli emas
            time.sleep(60 / rpm)  # bepul tarif limitiga urilmaslik uchun
    return records


def evaluate_config(cfg: Config, dataset, rpm: int, results_dir: Path) -> dict:
    records = predict(cfg, dataset, rpm, results_dir)
    scores = []
    for (_, gold), rec in zip(dataset, records):
        pred = Receipt.model_validate(rec["receipt"]) if rec.get("receipt") else None
        scores.append(score_receipt(gold, pred))

    ok = [r for r in records if not r.get("error")]
    n_ok = len(ok) or 1
    inp = sum(r["input_tokens"] for r in ok) / n_ok
    outp = sum(r["output_tokens"] for r in ok) / n_ok
    model = ok[0]["model"] if ok else "?"
    cost = cost_usd(model, inp, outp)

    # OCR shifti: haqiqiy narxlarning qanchasi OCR matnida umuman bor (faqat OCR usullari).
    ocr_hits = ocr_total = 0
    for (_, gold), rec in zip(dataset, records):
        if rec.get("ocr_text") is not None:
            h, t = ocr_price_recall(gold, rec["ocr_text"])
            ocr_hits, ocr_total = ocr_hits + h, ocr_total + t

    row = {"config": cfg.name, "description": cfg.description, "n": len(dataset)}
    row.update(aggregate(scores))
    row["ocr_ceiling"] = ocr_hits / ocr_total if ocr_total else None
    row.update(
        {
            "errors": len(records) - len(ok),
            "avg_seconds": sum(r["seconds"] for r in ok) / n_ok,
            "avg_input_tokens": inp,
            "avg_output_tokens": outp,
            "avg_llm_calls": sum(r["llm_calls"] for r in ok) / n_ok,
            "usd_per_1000": cost * 1000 if cost is not None else None,
            "model": model,
        }
    )
    return row


def write_report(rows: list[dict], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pct = lambda x: f"{x * 100:.1f}%"
    lines = [
        f"Cheklar soni: {rows[0]['n']}, LLM: {', '.join(sorted({r['model'] for r in rows} - {'none'})) or '-'}",
        "",
        "Self-correction ulushi (avg LLM chaqiruvlari): "
        + ", ".join(f"{r['config']}={r['avg_llm_calls']:.2f}" for r in rows),
        "",
        "| Konfiguratsiya | Nima qo'shildi | Item F1 | Strict F1 | Jami to'g'ri | Mukammal chek | OCR shifti | Vaqt, s | Token (kirish/chiqish) | $ / 1000 chek |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        usd = f"{r['usd_per_1000']:.2f}" if r["usd_per_1000"] is not None else "?"
        lines.append(
            f"| {r['config']} | {r['description']} | {pct(r['item_f1'])} | {pct(r['strict_f1'])} | "
            f"{pct(r['total_accuracy'])} | {pct(r['perfect_receipt'])} | "
            f"{pct(r['ocr_ceiling']) if r.get('ocr_ceiling') is not None else '-'} | {r['avg_seconds']:.1f} | "
            f"{r['avg_input_tokens']:.0f}/{r['avg_output_tokens']:.0f} | {usd} |"
        )
    (results_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="*", help="Faqat shu konfiguratsiyalar")
    parser.add_argument("--limit", type=int, help="Faqat birinchi N ta chek")
    parser.add_argument("--rpm", type=int, default=0, help="Daqiqasiga maksimal so'rov (0 = cheklovsiz)")
    parser.add_argument("--data", default=str(DATA), help="images/ va labels/ papkalari bor joy")
    parser.add_argument("--ocr-langs", help="Tesseract tillari, masalan CORD uchun 'eng' (standart: uzb+uzb_cyrl+rus)")
    args = parser.parse_args()
    if args.ocr_langs:
        os.environ["TESSERACT_LANGS"] = args.ocr_langs  # ocr.py shu o'zgaruvchini o'qiydi

    data_dir = Path(args.data)
    # Har bir to'plam natijalari alohida: results/ (standart) yoki results/cord/
    results_dir = RESULTS if data_dir == DATA else RESULTS / data_dir.name
    dataset = load_dataset(data_dir, args.limit)
    if not dataset:
        raise SystemExit("data/images va data/labels da juftlik topilmadi")
    configs = [c for c in CONFIGS if not args.configs or c.name in args.configs]

    rows = []
    for cfg in configs:
        print(f"\n▶ {cfg.name} ({len(dataset)} ta chek)", flush=True)
        rows.append(evaluate_config(cfg, dataset, args.rpm, results_dir))
    write_report(rows, results_dir)


if __name__ == "__main__":
    main()
