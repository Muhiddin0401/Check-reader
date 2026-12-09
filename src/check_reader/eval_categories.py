"""
Kategoriyalash usullarini solishtirish.

    uv run python -m check_reader.eval_categories

data/categories_gold.csv: "name,category" ko'rinishidagi qo'lda belgilangan mahsulotlar.

Metrikalar:
  - accuracy: to'g'ri topilganlar ulushi.
  - macro-F1: har bir kategoriya uchun F1 hisoblanib, o'rtachasi olinadi.
    Nima uchun kerak? Agar "Boshqa" kategoriyasida 7 ta, "Bakaleya"da 16 ta
    mahsulot bo'lsa, accuracy katta kategoriyalarga "og'ib" ketadi. Macro-F1
    kichik kategoriyalardagi xatolarni ham ko'rinadigan qiladi.
  - chalkashlik juftliklari (confusion): qaysi kategoriya qaysi biri bilan
    adashtirilyapti (masalan tuxum -> sut mahsulotlari).
"""

import csv
import time
from collections import Counter
from pathlib import Path

from check_reader.categories import CATEGORY_IDS
from check_reader.categorize import EmbeddingCategorizer, LlmCategorizer

GOLD = Path("data/categories_gold.csv")


def macro_f1(gold: list[str], pred: list[str]) -> float:
    f1s = []
    for c in CATEGORY_IDS:
        tp = sum(g == p == c for g, p in zip(gold, pred))
        fp = sum(p == c != g for g, p in zip(gold, pred))
        fn = sum(g == c != p for g, p in zip(gold, pred))
        if tp + fp + fn == 0:
            continue  # bu kategoriya ma'lumotda umuman yo'q
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def main() -> None:
    rows = list(csv.DictReader(GOLD.open(encoding="utf-8")))
    names = [r["name"] for r in rows]
    gold = [r["category"] for r in rows]

    lines = [
        f"Mahsulotlar soni: {len(names)}",
        "",
        "| Usul | Accuracy | Macro-F1 | Vaqt, s | API chaqiruvlari |",
        "|---|---|---|---|---|",
    ]
    errors_report = []
    for cat in (LlmCategorizer(), EmbeddingCategorizer()):
        start = time.perf_counter()
        # LLM uchun 25 tadan bo'lib yuboramiz: bitta chek ~ 5-25 mahsulot.
        pred = []
        for i in range(0, len(names), 25):
            pred += cat.categorize(names[i : i + 25])
        seconds = time.perf_counter() - start

        acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
        calls = cat.usage.calls if hasattr(cat, "usage") else cat.api_calls
        lines.append(f"| {cat.name} | {acc:.1%} | {macro_f1(gold, pred):.1%} | {seconds:.1f} | {calls} |")

        confusions = Counter((g, p) for g, p in zip(gold, pred) if g != p)
        errors_report.append(f"\n### {cat.name}: eng ko'p chalkashliklar (to'g'ri -> model)")
        errors_report += [f"- {g} -> {p}: {n} marta" for (g, p), n in confusions.most_common(5)]
        errors_report += [
            f"  - xato: \"{n}\" ({g} -> {p})" for n, g, p in zip(names, gold, pred) if g != p
        ][:10]

    report = "\n".join(lines + errors_report) + "\n"
    Path("results").mkdir(exist_ok=True)
    Path("results/CATEGORIES.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
