# Loyiha qanday qurilgan: qadamma-qadam tushuntirish

Bu hujjat loyihadagi har bir qarorni "nima", "nima uchun" va "alternativasi nima"
degan savollar orqali tushuntiradi. Oxirida intervyu savollari va javoblari bor.

---

## 1. Ma'lumot sxemasi (`schema.py`)

**Nima:** `Item` (bitta qator) va `Receipt` (butun chek) Pydantic modellari.

**Nima uchun Pydantic:** LLM matn qaytaradi. Sxema "shartnoma" vazifasini bajaradi:
JSON mos kelmasa, aniq xato chiqadi, xato jimgina o'tib ketmaydi.

**Pul uchun `Decimal`:** `0.1 + 0.2 = 0.30000000000000004` (float). Yaxlitlash ham
ishonchsiz: `round(2.675, 2) = 2.67`. Alternativa: pulni eng kichik birlikda `int`
sifatida saqlash (Stripe shunday qiladi).

**`Money` turi:** Python ichida Decimal, LLM sxemasida esa `"string"`. Sabab: JSON
soni ko'p kutubxonalarda float bo'lib o'qiladi.

**`total_matches()` xato tashlamaydi:** bitta noto'g'ri qator qolgan 19 tasini
yo'qotmasligi kerak. Haqiqiy cheklar ham nomuvofiq bo'lishi mumkin (`1-4.png`
namunasida mahsulotlar 16 500, ЖАМИ esa 77 590).

**`unit_price` ixtiyoriy:** ko'p cheklarda yozilmaydi. Majburiy qilsak, model
raqamni o'ylab topadi (hallucination).

## 2. Vision usuli (`vision_gemini.py`, `image_utils.py`)

**Oqim:** rasm → EXIF burilishini to'g'rilash → RGB → ≤1600 px JPEG → Gemini → JSON → Pydantic.

**Kichraytirish:** katta rasm = ko'p token = sekin va qimmat. Matn 1600 px da ham o'qiladi.

**Structured output (`response_json_schema`):** model faqat sxemaga mos JSON
qaytaradi. Bu JSON *shakl*ini kafolatlaydi, *ma'no*ni emas. Shuning uchun keyin
Pydantic yana tekshiradi: ikki qavatli himoya.

**`temperature=0`:** ijodkorlik kerak emas, eng ehtimolli javob olinadi.

**Qayta urinish:** 429 (limit) va 5xx (server) vaqtinchalik xatolar, shuning uchun
2, 4, 8 soniya kutib qayta urinamiz (exponential backoff). Kutish oshib borishi
serverga "nafas olish" imkonini beradi. 400/403 kutish bilan tuzalmaydi, darhol xato.

## 3. OCR + LLM usuli (`ocr.py`, `ocr_gemini.py`)

**Oqim:** rasm → Tesseract (kompyuterda, bepul) → matn → Gemini → JSON.

**OCR uchun ishlov vision'ning teskarisi:** Tesseract harf balandligi ~30 px
bo'lganda yaxshi ishlaydi, shuning uchun kichik rasmni *kattalashtiramiz*;
kulrang, avtokontrast va o'tkirlashtirish qo'llaymiz.

**`--psm 4`:** "bitta ustunli matn" rejimi. Chekda chapda nom, o'ngda narx bor;
standart rejim ularni alohida bloklar deb ajratib yuborishi mumkin.

**OCR prompti:** "OCR xato qiladi (O/0, l/1, З/3), arifmetika yordamida to'g'ri
raqamni aniqla" degan ko'rsatma qo'shilgan. OCR matni `<receipt_text>` teglari ichida
beriladi, shunda model ko'rsatma va ma'lumotni adashtirmaydi (prompt injection'dan ham himoya).

**Kuzatuv (namunalarimizda):** toza chekda OCR deyarli mukammal, g'ijim chekda esa
`(),286х20'400` kabi buzilgan raqamlar chiqadi. Vision bunday cheklarda kuchliroq.

| | Vision | OCR + LLM |
|---|---|---|
| G'ijim/xira chek | Yaxshiroq | OCR xatosi LLM'ga o'tadi |
| Token | Rasm ~1300+ | Matn kamroq |
| Maxfiylik | Rasm serverga ketadi | Faqat matn ketadi |
| Debug | Model nima ko'rganini bilmaymiz | OCR matnini ko'rish mumkin |

## 4. Umumiy interfeys (`base.py`, `factory.py`, `gemini_llm.py`)

**Strategy naqshi:** har bir usul `read(path) -> ReadResult` ni bajaradi. Baholash,
CLI va demo qaysi usul ishlayotganini bilmaydi. Yangi usul = yangi klass.

**Dependency injection:** Gemini client va OCR funksiyasi tashqaridan beriladi.
Testlarda soxta (fake) versiyalar ishlatiladi: internetsiz, bepul, tez va deterministik.

**DRY:** Gemini chaqiruvi, qayta urinish va token hisobi `gemini_llm.py` da bitta joyda.

## 5. Self-correction

Summa mos kelmasa, modelga **aniq raqamlar** bilan qayta murojaat qilamiz:
"yig'indi 9000, jami 31000; qatorni tushirib qoldirmadingmi?".

* Faqat mos kelmaganda ishlaydi, demak qo'shimcha xarajat faqat kerak bo'lganda.
* Tuzatilgan javob faqat summa haqiqatan mos kelsa qabul qilinadi: natija hech qachon yomonlashmaydi.
* Xavf: model summani "moslashtirish" uchun raqam to'qishi mumkin. Shuning uchun
  prompt buni taqiqlaydi va ablation haqiqiy foydani o'lchaydi.

## 6. Baholash (`metrics.py`, `evaluate.py`, `label.py`)

**Juftlash:** model va haqiqiy javobdagi mahsulotlar nomi bo'yicha fuzzy moslik
(difflib, chegara 0.6) bilan greedy juftlanadi. Summa bir xil bo'lsa kichik bonus beriladi.

**Metrikalar:**
* Precision past = ortiqcha qatorlar (masalan QQS qatori mahsulot deb olingan).
* Recall past = tushib qolgan qatorlar.
* Strict F1 = nom va summa ikkalasi to'g'ri. Eng muhim metrika.
* Micro-average: barcha mahsulotlar bitta hovuzda hisoblanadi.

**Ablation:** har qatorda bitta o'zgarish qo'shiladi (oddiy prompt → bizning prompt →
rasm ishlovi → self-correction). Shunda har bir g'oyaning hissasi alohida ko'rinadi.

**Kesh:** har bir javob diskka yoziladi, qayta ishga tushirishda API chaqirilmaydi.
Bepul tarif limitida ishni bir necha kunga bo'lish mumkin (idempotent ishlash).

**Model-assisted labeling:** Gemini qoralama yozadi, inson tekshiradi. Tez, lekin
"anchoring bias" xavfi bor: inson model xatosini o'tkazib yuborishi mumkin.

## 7. Kategoriyalash (`categorize.py`, `eval_categories.py`)

**Zero-shot LLM:** barcha nomlar bitta so'rovda (batching), javob raqam (index)
bo'yicha, kategoriya `enum` bilan cheklangan, shunda model yangi kategoriya o'ylab topa olmaydi.

**Embedding:** har bir matn ma'no vektoriga aylanadi. Kategoriya tavsifi ("prototip")
bilan mahsulot nomi orasidagi kosinus o'xshashligi eng katta bo'lgan kategoriya tanlanadi.
Vektorlar keshlanadi. Arzon, tez va deterministik, lekin "tushunish" sayozroq.

**Macro-F1:** kichik kategoriyalardagi xatolar ham ko'rinishi uchun.

## 8. Streamlit demo (`app/app.py`)

* Har bir bosishda skript qaytadan ishga tushadi, shuning uchun natijalar `st.session_state` da saqlanadi.
* `@st.cache_resource`: reader va categorizer bir marta yaratiladi.
* Diagramma: bitta o'lchov (so'm), shuning uchun bitta rang va kamayish tartibidagi gorizontal ustunlar.
  Legenda kerak emas, qiymatlar ustunlar yonida yoziladi.
* "Belgilash" sahifasi qoralamalarni rasm yonida tahrirlab, sxema tekshiruvidan o'tkazib saqlaydi.

---

## Intervyu savollari va javoblari

**1. Nima uchun float emas, Decimal?** Float ikkilik sanoq tizimida o'nlik kasrlarni
aniq saqlay olmaydi; pul summasi solishtirishda yolg'on nomuvofiqlik beradi.

**2. Structured output bo'lsa, Pydantic nima uchun kerak?** Structured output JSON
shaklini kafolatlaydi, qiymatlarni emas (manfiy narx, bo'sh nom). Bundan tashqari
provayder almashsa ham tekshiruv o'zimizda qoladi.

**3. Nima uchun summa nomuvofiqligida exception tashlamaysiz?** Ma'lumot yo'qolmasligi
uchun; bu signal, baholashda o'lchanadi va self-correction'ni ishga tushiradi.

**4. Vision va OCR+LLM ni qanday solishtirdingiz?** Bir xil cheklar, bir xil prompt
qoidalari, bir xil metrikalar bilan; aniqlik, vaqt, token va narx bo'yicha (README jadvali).

**5. LLM hallucination'ga qarshi nima qildingiz?** Promptda "raqam to'qima, null yoz";
ixtiyoriy maydonlar; arifmetik tekshiruv; self-correction faqat summa mos kelsa qabul qilinadi.

**6. Rate limit'ga qanday javob berasiz?** 429 da exponential backoff; baholashda `--rpm`
cheklovi va kesh bilan ishni bo'lib bajarish.

**7. Testlar API'siz qanday ishlaydi?** Dependency injection: soxta client tayyor
javoblar va xatolar qaytaradi. Testlar bizning mantiqni tekshiradi, model sifatini esa baholash.

**8. Metrikalaringiz nima?** Item precision/recall/F1, strict F1, jami summa aniqligi,
mukammal chek ulushi, vaqt, token, 1000 chek narxi. Kategoriyalash uchun accuracy va macro-F1.

**9. Mahsulotlarni qanday juftladingiz?** Normalizatsiya + difflib o'xshashligi,
0.6 chegara, greedy juftlash; bir xil summa uchun kichik bonus.

**10. Ablation nima va nima ko'rsatdi?** Har bir yaxshilanishni birma-bir qo'shib o'lchash.
(Natijalarni README jadvalidan ayting.)

**11. Embedding va LLM kategoriyalashning farqi?** LLM kontekstni tushunadi, lekin
qimmat va sekin; embedding arzon, tez, deterministik, lekin tavsiflar sifatiga bog'liq.
Amaliyotda gibrid ham mumkin: embedding ishonchi past bo'lsa, LLM'ga yuborish.

**12. Loyihani production'ga qanday olib chiqasiz?** Navbat (queue) va asinxron ishlov,
rasmlarni saqlash siyosati (shaxsiy ma'lumot), monitoring (summa nomuvofiqligi ulushi
sifat ko'rsatkichi sifatida), model versiyasini qayd etish, narx limitlari.

**13. Eng katta cheklovlar?** Kichik baholash to'plami, model yordamidagi belgilash
bias'i, kategoriyalar to'plami qo'lda yozilgan, bitta model provayderi.

---

## 9. CORD ochiq to'plami (`prepare_cord.py`)

**Nima uchun:** o'zbek cheklari hali kam. CORD (1000 ta Indoneziya cheki) tayyor, qo'lda
belgilangan va mustaqil: belgilarni Gemini yozmagan, demak anchoring bias yo'q, natijani
boshqalar ham takrorlay oladi.

**Konvertatsiya:** CORD'dagi `menu` → bizning `items`, `tax_price + service_price` →
`extra_charges`, `discount_price` → `discount`, `total_price` → `total`. "60.000" kabi
Indoneziya formatidagi sonlar `parse_amount` orqali 60000 ga aylanadi.

**Toza cheklarni tanlash:** narxsiz qatorlar, narxli "sub" qatorlari (masalan qo'shimcha
pishloq) yoki arifmetikasi mos kelmaydigan belgilar tashlanadi. Belgi bir ma'noli bo'lishi
uchun shunday qilindi, lekin bu to'plamni osonlashtiradi. README'da bu ochiq yozilgan.

**Qayta tarqatmaslik:** rasmlar repoga qo'shilmaydi, har kim skript orqali o'zi yuklab oladi.

## 10. `extra_charges` va `discount` maydonlari

CORD restoran cheklarida JAMI mahsulotlar yig'indisidan katta bo'ladi (soliq 10%, xizmat haqi).
Avvalgi `items_sum == total` tekshiruvi bunday cheklarni "xato" deb belgilardi va keraksiz
self-correction chaqiruvlarini ishga tushirardi. Endi formula:
`mahsulotlar + extra_charges − discount = total`. O'zbek cheklaridagi QQS narx ichida bo'ladi,
shuning uchun u `extra_charges` ga yozilmaydi (promptda alohida aytilgan).

**Intervyu savoli:** "Nima uchun sxemani o'zgartirdingiz?" Javob: yangi domen (restoran cheklari)
eski taxminni (jami = mahsulotlar yig'indisi) buzdi. Tekshiruv noto'g'ri signal bersa, u
self-correction'ni behuda ishga tushiradi va narxni oshiradi.
