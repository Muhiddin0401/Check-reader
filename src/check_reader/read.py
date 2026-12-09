"""
Buyruq qatori orqali ishlatish:

    uv run python -m check_reader.read samples/rasm.jpg
    uv run python -m check_reader.read samples/rasm.jpg --method ocr --show-ocr
    uv run python -m check_reader.read samples/* --self-correct
"""

import argparse

from check_reader.factory import make_reader


def main() -> None:
    # argparse: buyruq qatori argumentlarini o'qish uchun standart kutubxona.
    parser = argparse.ArgumentParser(description="Chek rasmidan mahsulot va narxlarni o'qish")
    parser.add_argument("images", nargs="+", help="Chek rasmlari")
    parser.add_argument("--method", choices=["vision", "ocr", "ocr_rules"], default="vision")
    parser.add_argument("--prompt", choices=["plain", "detailed"], default="detailed")
    parser.add_argument("--no-prep", action="store_true", help="Rasmga ishlov bermaslik")
    parser.add_argument("--self-correct", action="store_true", help="Summa mos kelmasa qayta so'rash")
    parser.add_argument("--show-ocr", action="store_true", help="OCR matnini ham ko'rsatish")
    args = parser.parse_args()

    reader = make_reader(args.method, args.prompt, not args.no_prep, args.self_correct)

    for path in args.images:
        print(f"\n=== {path} ===")
        result = reader.read(path)
        receipt = result.receipt

        if args.show_ocr and result.ocr_text:
            print("--- OCR matni ---")
            print(result.ocr_text)
            print("-----------------")

        print(receipt.model_dump_json(indent=2))
        status = "MOS ✅" if receipt.total_matches() else "MOS EMAS ⚠️"
        print(f"Mahsulotlar yig'indisi: {receipt.items_sum()} | Chek jami: {receipt.total} | {status}")
        extra = " | self-correction ishladi" if result.corrected else ""
        print(
            f"Usul: {result.method} | Model: {result.model} | Vaqt: {result.seconds}s | "
            f"Tokenlar: {result.input_tokens} kirish, {result.output_tokens} chiqish | "
            f"LLM chaqiruvlari: {result.llm_calls}{extra}"
        )


if __name__ == "__main__":
    main()
