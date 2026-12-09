"""
Streamlit demo:  uv run streamlit run app/app.py

Ikki sahifa:
  1. "Chekni o'qish": rasm yuklanadi -> mahsulotlar jadvali, kategoriyalar,
     summa tekshiruvi va kategoriyalar bo'yicha xarajatlar diagrammasi.
  2. "Belgilash": data/drafts dagi qoralamalarni rasm yonida tekshirib,
     tuzatib, data/labels ga saqlash (baholash to'plamini yig'ish uchun).

Streamlit qanday ishlaydi (intervyu savoli): har bir tugma bosilganda butun skript
yuqoridan pastgacha QAYTA ishga tushadi. Shuning uchun natijalarni
st.session_state'da saqlaymiz, aks holda ular har safar yo'qoladi.
"""

import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from check_reader.categories import label
from check_reader.categorize import EmbeddingCategorizer, LlmCategorizer
from check_reader.base import ReadResult
from check_reader.factory import make_reader
from check_reader.gemini_llm import is_daily_quota
from check_reader.schema import Receipt

ROOT = Path(__file__).resolve().parent.parent  # Streamlit Cloud'da ham ishlashi uchun to'liq yo'l
DATA = ROOT / "data"
DEMO = Path(__file__).resolve().parent / "demo"

# Streamlit Cloud'da kalit repoda emas, "Secrets" bo'limida saqlanadi (st.secrets).
# Kodning qolgan qismi os.environ'dan o'qiydi, shuning uchun secrets'ni u yerga ko'chiramiz.
# Lokalda secrets fayli yo'q: unda .env ishlatiladi (gemini_llm.py ichida load_dotenv).
try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "TESSERACT_LANGS"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:  # secrets.toml umuman yo'q bo'lsa Streamlit xato beradi
    pass

METHODS = {
    "vision": "Gemini Vision (tavsiya etiladi)",
    "ocr": "Tesseract OCR + Gemini (taqqoslash uchun)",
    "ocr_rules": "Tesseract + qoidalar (kuchsiz bazaviy usul, faqat taqqoslash uchun)",
}
QUOTA_MSG = (
    "⏳ Bugungi bepul Gemini limiti tugadi (kuniga ~20 so'rov). Ertaga qayta urinib ko'ring. "
    "Tayyor natijani ko'rish uchun \"Namuna chekni ko'rish\" tugmasini bosing."
)
BAR_COLOR = "#2a78d6"  # bitta seriya: bitta rang, legenda kerak emas

st.set_page_config(page_title="Chek o'quvchi", page_icon="🧾", layout="wide")


@st.cache_resource  # reader'lar bir marta yaratiladi, har qayta ishga tushishda emas
def get_reader(method, self_correct):
    return make_reader(method, "detailed", True, self_correct)


@st.cache_resource
def get_categorizer(kind):
    return LlmCategorizer() if kind == "LLM (zero-shot)" else EmbeddingCategorizer()


def load_demo():
    """Oldindan saqlangan natija: mehmon Gemini limitini sarflamasdan natijani ko'radi."""
    data = json.loads((DEMO / "cord_test_004.json").read_text(encoding="utf-8"))
    result = ReadResult(
        receipt=Receipt.model_validate(data["receipt"]),
        method=data["method"] + " (oldindan saqlangan)",
        model=data["model"],
        seconds=data["seconds"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        llm_calls=data["llm_calls"],
        corrected=data["corrected"],
    )
    image = (DEMO / "cord_test_004.jpg").read_bytes()
    return "Namuna: CORD cheki (Indoneziya)", image, result, data["categories"]


def fmt(x: Decimal) -> str:
    return f"{x:,.0f}".replace(",", " ")


def spending_chart(df: pd.DataFrame):
    by_cat = df.groupby("Kategoriya", as_index=False)["Summa"].sum().sort_values("Summa", ascending=False)
    base = alt.Chart(by_cat).encode(
        y=alt.Y("Kategoriya:N", sort="-x", title=None),
        x=alt.X("Summa:Q", title="So'm", axis=alt.Axis(grid=True, gridOpacity=0.3)),
        tooltip=[alt.Tooltip("Kategoriya:N"), alt.Tooltip("Summa:Q", format=",.0f", title="So'm")],
    )
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, height=18)
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Summa:Q", format=",.0f"))
    return (bars + labels).properties(height=40 * len(by_cat) + 20)


def page_read():
    st.title("🧾 Chek o'quvchi")
    with st.sidebar:
        # Oddiy mehmon eng kuchsiz usulni tasodifan tanlamasligi uchun boshqa usullar yashirin.
        compare = st.toggle("Boshqa usullar bilan taqqoslash", help="Baholashdagi bazaviy usullar: natijasi ancha yomonroq")
        method = st.radio("Usul", list(METHODS), format_func=METHODS.get) if compare else "vision"
        if method == "ocr_rules":
            st.caption("⚠️ LLM'siz, faqat Tesseract va oddiy qoidalar. Telefon rasmlarida ko'pincha noto'g'ri o'qiydi.")
        self_correct = st.checkbox("Self-correction", value=True, help="Summa mos kelmasa, modeldan qayta so'raladi")
        cat_kind = st.radio("Kategoriyalash", ["LLM (zero-shot)", "Embedding"])
        if st.button("Tarixni tozalash"):
            st.session_state.history = []

    st.session_state.setdefault("history", [])
    st.caption(
        "Chek rasmini yuklang: mahsulotlar, narxlar va xarajat kategoriyalari ajratiladi. "
        "Demo bepul Gemini tarifida ishlaydi (kuniga ~20 so'rov), shuning uchun avval namunani ko'ring."
    )
    if st.button("👀 Namuna chekni ko'rish (limit sarflanmaydi)"):
        st.session_state.history.append(load_demo())
    files = st.file_uploader("Chek rasmlarini yuklang", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)

    if files and st.button("O'qish", type="primary"):
        reader, cat = get_reader(method, self_correct), get_categorizer(cat_kind)
        for f in files:
            with st.spinner(f"{f.name} o'qilmoqda..."):
                # Reader fayl yo'lini kutadi, shuning uchun vaqtinchalik faylga yozamiz.
                with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
                    tmp.write(f.getvalue())
                try:
                    result = reader.read(tmp.name)
                    try:
                        cats = cat.categorize([i.name for i in result.receipt.items])
                    except Exception as e:  # kategoriyalash ishlamasa ham o'qilgan chek yo'qolmasin
                        cats = ["other"] * len(result.receipt.items)
                        st.warning(QUOTA_MSG if is_daily_quota(e) else f"Kategoriyalash ishlamadi: {e}")
                    st.session_state.history.append((f.name, f.getvalue(), result, cats))
                except Exception as e:
                    st.error(QUOTA_MSG if is_daily_quota(e) else f"{f.name}: {e}")
                finally:
                    Path(tmp.name).unlink(missing_ok=True)

    if not st.session_state.history:
        st.info("Rasm yuklang va \"O'qish\" tugmasini bosing.")
        return

    all_rows = []
    for name, image, result, cats in st.session_state.history:
        r = result.receipt
        rows = [
            {"Chek": name, "Mahsulot": i.name, "Miqdor": float(i.quantity), "Summa": float(i.line_total), "Kategoriya": label(c)}
            for i, c in zip(r.items, cats)
        ]
        all_rows += rows
        with st.expander(f"{name}: {r.store_name or 'do‘kon noma’lum'}, {fmt(r.total)} {r.currency}", expanded=len(st.session_state.history) == 1):
            left, right = st.columns([1, 2])
            left.image(image, width="stretch")
            right.dataframe(pd.DataFrame(rows).drop(columns="Chek"), hide_index=True, width="stretch")
            if r.total == 0:
                right.warning("⚠️ Chek jamisi (JAMI qatori) topilmadi, shuning uchun summa tekshirilmadi.")
            elif r.total_matches():
                right.success(f"✅ Mahsulotlar yig'indisi chek jamisiga teng: {fmt(r.total)} {r.currency}")
            else:
                right.warning(f"⚠️ Yig'indi {fmt(r.items_sum())}, chekdagi jami {fmt(r.total)}. Tekshirib ko'ring.")
            right.caption(
                f"{result.method} · {result.model} · {result.seconds}s · "
                f"{result.input_tokens}+{result.output_tokens} token · {result.llm_calls} chaqiruv"
                + (" · self-correction ishladi" if result.corrected else "")
            )
            if result.ocr_text:
                right.text_area("OCR matni", result.ocr_text, height=150)

    df = pd.DataFrame(all_rows)
    currencies = {res.receipt.currency for _, _, res, _ in st.session_state.history}
    cur = currencies.pop() if len(currencies) == 1 else ""
    # Bu mahsulot qatorlari yig'indisi: chegirma/soliq kirmaydi, shuning uchun chek jamisidan farq qilishi mumkin.
    st.subheader(f"Xarajatlar kategoriyalar bo'yicha (mahsulotlar {fmt(Decimal(str(df['Summa'].sum())))} {cur})")
    st.altair_chart(spending_chart(df), width="stretch")
    with st.expander("Jadval ko'rinishida"):
        st.dataframe(df.groupby("Kategoriya", as_index=False)["Summa"].sum().sort_values("Summa", ascending=False), hide_index=True)
    st.download_button("CSV yuklab olish", df.to_csv(index=False).encode("utf-8"), "xarajatlar.csv")


def page_label():
    st.title("✏️ Belgilash (baholash to'plami uchun)")
    st.caption("Qoralamalar: `uv run python -m check_reader.label`. Har bir qatorni rasmga qarab tekshiring!")
    drafts = sorted((DATA / "drafts").glob("*.json")) if (DATA / "drafts").exists() else []
    todo = [d for d in drafts if not (DATA / "labels" / d.name).exists()]
    if not todo:
        st.success("Tekshiriladigan qoralama yo'q.")
        return
    draft = st.selectbox("Qoralama", todo, format_func=lambda p: p.stem)
    images = [p for p in (DATA / "images").glob(f"{draft.stem}.*")]
    data = json.loads(draft.read_text(encoding="utf-8"))

    left, right = st.columns([1, 2])
    if images:
        left.image(str(images[0]), width="stretch")
    store = right.text_input("Do'kon", data.get("store_name") or "")
    date = right.text_input("Sana", data.get("date") or "")
    items = right.data_editor(pd.DataFrame(data["items"]), num_rows="dynamic", width="stretch")
    total = right.text_input("Jami (total)", str(data["total"]))

    if right.button("✅ To'g'ri, saqlash", type="primary"):
        records = items.astype(object).where(items.notna(), None).to_dict("records")
        receipt = Receipt.model_validate(
            {"store_name": store or None, "date": date or None, "items": records, "total": total}
        )  # saqlashdan oldin ham sxema tekshiruvi
        (DATA / "labels").mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / draft.name).write_text(receipt.model_dump_json(indent=2), encoding="utf-8")
        st.success(f"Saqlandi: data/labels/{draft.name}")
        st.rerun()


page = st.sidebar.radio("Sahifa", ["Chekni o'qish", "Belgilash"])
# Oddiy if/else: "a() if ... else b()" ifodasi Streamlit "magic" orqali ekranga "None" deb chiqib qolardi.
if page == "Chekni o'qish":
    page_read()
else:
    page_label()
