# check-reader: chek rasmidan tuzilgan va kategoriyalangan xarajatlar

Do'kon cheklari rasmidan mahsulot nomlari va narxlarini o'qiydi (o'zbek va rus tillari,
lotin va kirill alifbolari), natijani tekshiradi va har bir mahsulotni xarajat
kategoriyasiga ajratadi. Loyihaning maqsadi turli yondashuvlarni **taxmin bilan emas,
raqamlar bilan** solishtirish.

![pipeline](docs/pipeline.svg)

## Nima qiladi

| Bosqich | Solishtiriladigan usullar |
|---|---|
| O'qish | **A. Gemini Vision** (rasm → JSON), **B. Tesseract OCR + Gemini** (rasm → matn → JSON) va **C. Tesseract + regex** (LLM'siz bazaviy chiziq) |
| Tekshiruv | Pydantic sxemasi + arifmetika: `mahsulotlar + qo'shimcha to'lovlar − chegirma = jami` |
| Self-correction | Tekshiruv o'tmasa, modelga aniq farq ko'rsatilib qayta so'raladi (natija faqat summa to'g'ri chiqsa qabul qilinadi) |
| Kategoriyalash | **Zero-shot LLM** (bitta so'rov, `enum` bilan cheklangan) va **embedding** (`gemini-embedding-2`, eng yaqin prototip, keshlanadi) |
| Demo | Streamlit: chek yuklanadi, mahsulotlar, kategoriyalar, summa tekshiruvi va xarajatlar diagrammasi ko'rsatiladi |

## Natijalar

<!-- RESULTS_START -->
**CORD, dastlabki natijalar (2026-12-09).** Gemini bepul tarifi kuniga ~10–20 so'rovga ruxsat
beradi, shuning uchun Gemini usullari hozircha faqat **8 ta chekda (13 ta mahsulot)** baholandi.
Raqamlar faqat yo'nalishni ko'rsatadi, to'liq 50 talik baholash keyinroq qo'shiladi.

| Usul (8 ta umumiy chek) | Item F1 | Strict F1 | Jami to'g'ri | Mukammal chek | OCR shifti | Vaqt, s | LLM chaqiruvi |
|---|---|---|---|---|---|---|---|
| `ocr_rules`: Tesseract + regex, LLM yo'q | 16.7% | 16.7% | 50.0% | 12.5% | 30.8% | 1.1 | 0 |
| `ocr_full`: Tesseract + Gemini + self-correction | 42.1% | 42.1% | 62.5% | 37.5% | 30.8% | 24.3 | 1.13 |
| `vision_full`: Gemini Vision + self-correction | 92.9% | 92.9% | 100% | 87.5% | - | 21.5 | 1.0 |

`ocr_rules` to'liq **50 ta** chekda: Item F1 43.3%, Strict F1 25.1%, jami to'g'ri 32%, OCR shifti 50.4%, narxi $0.

**OCR shifti** = haqiqiy narxlarning qanchasi Tesseract matnida umuman uchraydi. Bu OCR usullari
uchun yuqori chegara: OCR o'qimagan raqamni keyingi bosqich tiklay olmaydi.

Xulosalar:
* Bir xil OCR matnida Gemini oddiy qoidalarga nisbatan Strict F1 ni 16.7% dan 42.1% ga ko'taradi: bu LLM bosqichining hissasi.
* OCR usullarining asosiy to'sig'i Tesseract'ning o'zi (xira telefon rasmlari). Vision bu bosqichni chetlab o'tadi.
* OCR oldi ishlovi o'lchov bilan tanlandi: adaptiv threshold + 1800 px + `--psm 6` OCR shiftini ~23% dan ~52% ga ko'tardi (25 ta chekda, tafsilot `ocr.py` da).
<!-- RESULTS_END -->

### Ablation nima?

Har bir qatorda faqat **bitta** o'zgarish qo'shiladi, shuning uchun har bir g'oyaning hissasi alohida ko'rinadi:

| Konfiguratsiya | O'zgarish |
|---|---|
| `vision_plain` | Vision, bir qatorli oddiy prompt, ishlovsiz rasm |
| `vision_prompt` | + chekka xos qoidalar (ajratgichlar, QQS/to'lov qatorlari, tortiladigan mahsulotlar) |
| `vision_prep` | + rasmni kichraytirish (EXIF burilishi, ≤1600 px JPEG) |
| `vision_full` | + self-correction |
| `ocr_plain` … `ocr_full` | xuddi shu zinapoya OCR + LLM uchun |

## Metrikalar

* **Item precision / recall / F1:** model topgan mahsulotlar haqiqiy mahsulotlar bilan nom bo'yicha taxminiy moslik (fuzzy matching) orqali juftlanadi (greedy, chegara 0.6).
* **Strict F1:** mahsulot faqat nomi ham, summasi ham to'g'ri bo'lsagina hisobga olinadi. Foydalanuvchi uchun eng muhim raqam shu.
* **Jami summa aniqligi** va **mukammal chek ulushi** (barcha mahsulotlar va jami to'g'ri).
* **Vaqt, tokenlar, 1000 chek narxi** (pullik tarif narxlari `pricing.py` da).
* Kategoriyalash: **accuracy** va **macro-F1** (kichik kategoriyalar ham hisobga olinishi uchun), eng ko'p chalkashliklar ro'yxati bilan.

## Asosiy dizayn qarorlari

* **Pul uchun `Decimal`, LLM'ga esa matn sifatida beriladi:** float `0.1` ni aniq saqlay olmaydi, JSON soni esa ko'p joyda float bo'lib o'qiladi.
* **Ikki qavatli tekshiruv:** structured output JSON *shakli*ni kafolatlaydi, Pydantic esa *qiymatlar*ni tekshiradi (manfiy narx, bo'sh nom).
* **Summa tekshiruvi xato emas, signal:** bitta noto'g'ri qator qolgan 19 tasini yo'qotmasligi kerak. Haqiqiy cheklar ham nomuvofiq bo'lishi mumkin.
* **Strategy naqshi:** har bir usul `read(path) -> ReadResult` ni bajaradi, shuning uchun baholash, CLI va demo qaysi usul ishlayotganini bilmaydi.
* **Dependency injection:** Gemini client va OCR funksiyasi tashqaridan beriladi. Barcha testlar soxta client bilan internetsiz ishlaydi.
* **Exponential backoff** faqat 429/5xx xatolarida, 4xx xatolarida darhol to'xtaydi.
* **Javoblar keshi:** bepul tarif limitida baholashni bir necha kunga bo'lib bajarish mumkin.
* **Model yordamida belgilash:** Gemini qoralama yozadi, inson tekshiradi (anchoring bias xavfi haqida ogohlantirish bilan).

## Baholash to'plami

Hozircha **CORD** (naver-clova-ix/cord-v2, CC-BY-4.0) test bo'limidan olingan 50 ta chek ishlatiladi.
Bu Indoneziya do'kon va restoranlari cheklari, qo'lda belgilangan va mustaqil (belgilarni bizning model yozmagan).

Cheklovlar:
* Til va format o'zbek cheklaridan farq qiladi. O'zbek cheklari to'plami keyinroq qo'shiladi.
* Faqat "toza" cheklar olingan (har bir qatorda narx bor, narxli qo'shimcha qatorlar yo'q, belgi arifmetik jihatdan to'g'ri). Bu to'plamni biroz osonlashtiradi.
* 50 ta chek kichik to'plam, shuning uchun bir necha foizlik farqlar tasodifiy bo'lishi mumkin.
* Kategoriyalash `data/categories_gold.csv` dagi 101 ta qo'lda yozilgan mahsulot nomida baholanadi, ular haqiqiy cheklardan tasodifiy tanlanmagan.

## Ishga tushirish

```bash
# 1. uv va Tesseract'ni o'rnating (uzb, uzb_cyrl, rus til paketlari bilan)
# 2. Kalitni sozlang
cp .env.example .env          # .env ichiga GEMINI_API_KEY yozing

uv run --group dev pytest                                    # oflayn testlar
uv run python -m check_reader.read rasm.jpg --method ocr --show-ocr --self-correct
uv run streamlit run app/app.py                              # demo + belgilash sahifasi

uv run --group eval python -m check_reader.prepare_cord --n 50   # CORD'ni yuklab olish
uv run python -m check_reader.evaluate --data data/cord --ocr-langs eng --rpm 8  # ablation (CORD inglizcha/indonezcha)
uv run python -m check_reader.eval_categories                    # kategoriyalash

uv run python -m check_reader.label                          # o'z cheklaringiz uchun qoralamalar
```

## Onlayn demo (Streamlit Community Cloud)

* Bog'liqliklar `uv.lock` dan o'rnatiladi, Tesseract esa `packages.txt` orqali (apt).
* `GEMINI_API_KEY` repoda emas, Streamlit Cloud'ning **Secrets** bo'limida saqlanadi (`app.py` uni `st.secrets` dan o'qiydi).
* Bepul tarif kuniga ~20 so'rov beradi. Shuning uchun ilovada limitsiz "Namuna chek" (oldindan saqlangan natija) va
  LLM'siz "Tesseract + qoidalar" usuli bor. Limit tugasa, foydalanuvchiga tushunarli xabar chiqadi.
* Namuna rasm `app/demo/cord_test_004.jpg`: CORD to'plamidan (naver-clova-ix/cord-v2, CC-BY-4.0).

## Loyiha tuzilishi

```
src/check_reader/
  schema.py            Receipt / Item modellari, Money turi, summa tekshiruvi
  prompts.py           oddiy va batafsil promptlar, OCR va self-correction promptlari
  gemini_llm.py        Gemini chaqiruvlari, qayta urinish, token hisobi, self-correction
  vision_gemini.py     A usul
  ocr.py, ocr_gemini.py  B usul
  rules_parser.py      C usul: LLM'siz qoidalar (bazaviy chiziq)
  factory.py           konfiguratsiyadan reader yaratish
  metrics.py           mahsulotlarni juftlash va metrikalar
  evaluate.py          kesh bilan ablation
  prepare_cord.py      CORD'ni bizning formatga o'tkazish
  categories.py, categorize.py, eval_categories.py
  label.py             model yordamida belgilash
app/app.py             Streamlit demo
docs/TUSHUNTIRISH.md   har bir qarorning batafsil tushuntirishi va intervyu savollari
```

## Maxfiylik

Cheklarda shaxsiy ma'lumot bo'lishi mumkin (karta raqamlari, kassir ismi). Repoga faqat
tarqatishga ruxsat bor cheklarni qo'shing. `.env` va CORD rasmlari `.gitignore` da.
