"""
Mahsulot kategoriyalari.

Har bir kategoriya uchun: o'zbekcha nom va "tavsif" (description). Tavsif ikki
joyda ishlatiladi:
  1. LLM promptida: modelga kategoriya chegarasini tushuntiradi.
  2. Embedding usulida: kategoriyaning "prototip" matni sifatida vektorga aylanadi.
Misollar ataylab o'zbek lotin, kirill va rus tillarida yozilgan, chunki cheklar shunday.
"""

CATEGORIES: dict[str, tuple[str, str]] = {
    "bread": ("Non va un mahsulotlari", "non, lavash, batón, хлеб, нон, булочка, un, мука, макароны, хлебцы"),
    "dairy": ("Sut mahsulotlari", "sut, qatiq, suzma, pishloq, молоко, кефир, сметана, творог, сыр, йогурт, масло сливочное"),
    "meat": ("Go'sht, parranda, baliq", "go'sht, tovuq, mol go'shti, kolbasa, sosiska, мясо, курица, колбаса, сосиски, рыба, тухум, яйца, tuxum"),
    "produce": ("Meva va sabzavot", "olma, banan, pomidor, bodring, kartoshka, piyoz, sabzi, овощи, фрукты, яблоки, огурцы, помидоры, морковь, зелень"),
    "grocery": ("Bakaleya", "guruch, shakar, tuz, yog', choy, kofe, рис, сахар, соль, масло подсолнечное, крупа, гречка, чай, кофе, специи, консервы"),
    "drinks": ("Ichimliklar", "suv, gazlangan suv, sharbat, kola, вода, сок, газировка, лимонад, энергетик, пиво"),
    "sweets": ("Shirinliklar va gazaklar", "shokolad, pechenye, konfet, vafli, chips, шоколад, печенье, конфеты, вафли, торт, мороженое, чипсы, орехи"),
    "household": ("Uy-ro'zg'or va gigiyena", "sovun, shampun, kir yuvish kukuni, tish pastasi, salfetka, paket, мыло, шампунь, порошок, зубная паста, салфетки, пакет"),
    "other": ("Boshqa", "yuqoridagilarga mos kelmaydigan har qanday mahsulot yoki xizmat"),
}

CATEGORY_IDS = list(CATEGORIES)


def label(category_id: str) -> str:
    """Kategoriya ID'sidan o'zbekcha nomni qaytaradi."""
    return CATEGORIES[category_id][0]
