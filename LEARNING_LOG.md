# LEARNING_LOG

Har bosqich oxirida qisqa yozuv: nima qilindi, nega, nimani o'rgandim.

---

## 0-bosqich — Setup (2026-12-04)

**Nima qilindi**
- Papkalar: `data/`, `notebooks/`, `figures/`.
- `CLAUDE.md` — loyiha qoidalari va bosqichlar.
- `requirements.txt` — 9 ta paket, aniq versiyalar bilan qotirilgan.
- `.gitignore` — `data/`, `.venv/`, `.ipynb_checkpoints/`, `__pycache__/`.
- `.venv` virtual muhiti yaratildi, barcha paketlar o'rnatildi va import tekshirildi.

**Nega**
- Virtual muhit: loyiha paketlari tizimdagi boshqa loyihalar bilan aralashmaydi.
- Versiyalarni qotirish: oradan yarim yil o'tib ham xuddi shu natijalarni qayta olish
  mumkin bo'lsin (kutubxona yangilanishi metrikalarni ozgina o'zgartirishi mumkin).
- `data/` git'dan tashqarida: Kaggle datasetini qayta tarqatish litsenziyaga zid
  bo'lishi mumkin, va katta fayllar repoga kirmasligi kerak.

**Duch kelingan muammo**
- xgboost va lightgbm macOS'da `libomp.dylib` topilmadi degan xato berdi. Ikkalasi ham
  parallel hisoblash uchun OpenMP'dan foydalanadi. Yechim: `brew install libomp`.

**Data qayerdan olindi**
- Kaggle API kaliti yo'q edi, shuning uchun asl Kaggle train qismining OpenML'dagi
  nusxasi ishlatildi: dataset ID 45577 "Give-Me-Some-Credit"
  (https://www.openml.org/d/45577, parquet: `data.openml.org/datasets/0004/45577/dataset_45577.pq`).
- Parquet → `data/cs-training.csv` (Kaggle formatida: birinchi ustun nomsiz ID, 1..150000).
- Moslik tekshiruvi: 150 000 qator, 11 ustun (nomlari Kaggle bilan bir xil), defolt
  ulushi 0.06684, yo'qolganlar: MonthlyIncome 29 731, NumberOfDependents 3 924.
- O'qish: `pd.read_csv("data/cs-training.csv", index_col=0)`.

**O'rgandim**
- _(o'zim to'ldiraman)_

---

## 1-bosqich — EDA (2026-12-04)

**Nima qilindi:** `notebooks/01_eda.ipynb` — shakl, NaN, target taqsimoti, outlier'lar,
96/98 anomaliyasi, target bilan bog'liqlik. Grafiklar `figures/01_*.png`.
Hech narsa fit qilinmadi — faqat kuzatish.

**Asosiy faktlar (notebook'dan)**
- 150 000 × 11; 609 takroriy qator (0.41%).
- Defolt: 10 026 ta (6.684%) → 1:14 nomutanosiblik → accuracy yaroqsiz, stratify shart.
- NaN: MonthlyIncome 29 731 (19.8%), NumberOfDependents 3 924 (2.6%).
  Dependents NaN bo'lgan hamma 3 924 qatorda Income ham NaN.
  NaN bo'lganlarda defolt pastroq (Income: 5.61% va 6.95%) → yo'qlik tasodifiy emas.
- DebtRatio: Income NaN qatorlarda mediana 1 159 (mavjudlarda 0.296) →
  daromad yo'q bo'lsa nisbat emas, qarz summasi yozilgan ko'rinadi.
- RevolvingUtil: 3 321 qator >1, 241 qator >10. (1, 2] oralig'ida defolt 40.1%,
  lekin >10 da 7.05% → juda katta qiymatlar xato yozuv, xavf signali emas.
- age: bitta age=0 qator, 13 ta >100.
- 96/98: 269 qator, hammasida uchala kechikish ustuni birga 96/98,
  defolt 54.65% (qolganlarda 6.6%) → bu "kod", lekin kuchli signal.
- Eng kuchli bog'liqlik (Spearman): 90+ kun kechikish 0.342, 60-89 0.277,
  30-59 0.257, RevolvingUtil 0.240, age -0.117. DebtRatio xom holatda 0.021 (monoton emas).

**O'rgandim**
- _(o'zim to'ldiraman)_
