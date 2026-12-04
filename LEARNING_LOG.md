# LEARNING_LOG

Har bosqich oxirida qisqa yozuv: nima qilindi, nega, nimani o'rgandim.
Barcha raqamlar bajarilgan notebook'lardan olingan.

## Mundarija
- [0 — Setup](#0-bosqich--setup-2026-12-04)
- [1 — EDA](#1-bosqich--eda-2026-12-04)
- [2 — Tozalash va feature'lar](#2-bosqich--tozalash-va-featurelar-2026-12-05)
- [3 — Modellar va CV](#3-bosqich--modellar-va-cv-2026-12-05)
- [4 — Test baholash va SHAP](#4-bosqich--test-baholash-va-shap-2026-12-05)
- [5 — Yakun](#5-bosqich--yakun-2026-12-05)
- [Ochiq tekshiruv savollari](#ochiq-tekshiruv-savollari)

## Butun loyihadan 5 ta asosiy saboq
1. **Split har narsadan oldin, tozalash pipeline ichida.** `CreditCleaner` faqat train'da (CV'da
   har fold'da) fit qilinadi — test va validation tozalash parametrlariga ta'sir qilmaydi.
2. **Nomutanosib klassda accuracy yolg'on gapiradi.** 6.68% defoltda "hammaga 0" = 93% accuracy.
   AUC/Gini/KS tartibni baholaydi.
3. **"Anomaliya" ko'pincha signal.** 96/98 kodli qatorlarda defolt 54.7%, daromadi yo'qlarda
   esa past — ularni o'chirish o'rniga flag qilish ma'lumotni saqlaydi.
4. **Kichik farqni shovqindan ajrat.** XGBoost va LightGBM farqi (0.0005) fold std'sidan (~0.003)
   ancha kichik — "g'olib" amalda yo'q.
5. **Korrelyatsiyalangan feature'lar talqinni buzadi.** LogReg'da ham, SHAP'da ham
   `NumberOfTime30-59...` belgisi `total_late` bilan bo'lishish sabab mantiqqa zid chiqdi.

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

---

## 2-bosqich — Tozalash va feature'lar (2026-12-05)

**Nima qilindi:** `notebooks/02_features.ipynb` + `src/features.py` (`CreditCleaner`).
- Split: 80/20, stratified, random_state=42 → train 120 000 (defolt 0.06684),
  test 30 000 (0.06683). Xom split'lar `data/train.csv`, `data/test.csv` ga saqlandi.
- Takroriylar (609) o'chirilmadi: 98% da DebtRatio=0, 85% da daromad NaN — bo'sh
  profilli turli odamlar bo'lishi ehtimoli yuqori.
- `CreditCleaner` (fit faqat train'da):
  1. 96/98 → `late_code_9x` flag + uchala ustun 0 ga (train'da 214 qator, defolt 54.67%).
  2. `income_missing` flag (23 675 qator, defolt 5.57% va 6.96%).
  3. RevUtil > 10 va age < 18 → NaN → train median (190 va 1 qator).
  4. NaN: MonthlyIncome → median 5 390, Dependents → moda 0, RevUtil → 0.1524, age → 52.
  5. 99-kvantilda qirqish: RevUtil 1.067, DebtRatio 4 977, MonthlyIncome 23 000.
  6. Yangi: `total_late` (Spearman 0.331), `income_per_person` (−0.075, MonthlyIncome −0.061).

**Nega sinf (fit/transform)?** 3-bosqichda CV ichida har fold'da qayta fit qilish uchun —
aks holda validation fold'lar median/kvantillarga "sizib" kiradi.

**Kuzatuv:** 96/98 ni 0 qilgach, 90DaysLate Spearman'i (train) 0.3437 dan 0.3336 ga tushdi — signal
yo'qolmadi, `late_code_9x` flag'iga ko'chdi. DebtRatio hali ham aralash (nisbat va summa),
bu LogReg uchun muammo bo'lib qolishi mumkin.

**O'rgandim**
- _(o'zim to'ldiraman)_

---

## 3-bosqich — Modellar va CV (2026-12-05)

**Nima qilindi:** `notebooks/03_models.ipynb`. Faqat train (120 000). 4 ta Pipeline
(`CreditCleaner` → [log1p] → [StandardScaler] → model), 5-fold StratifiedKFold (random_state=42).
Tozalash har fold ichida qayta fit qilinadi. Test'ga tegilmadi. Yakuniy modellar butun
train'da fit qilinib `models/*.joblib` ga saqlandi.

**CV natijalari (val ROC-AUC, 5 fold o'rtacha ± std)**
| Model | val AUC | Gini | train AUC | train−val |
|---|---|---|---|---|
| XGBoost | 0.8655 ± 0.0036 | 0.7309 | 0.8847 | 0.0192 |
| LightGBM | 0.8650 ± 0.0032 | 0.7299 | 0.8976 | 0.0326 |
| LogReg + log1p | 0.8556 ± 0.0040 | 0.7111 | 0.8559 | 0.0003 |
| LogReg | 0.8555 ± 0.0039 | 0.7111 | 0.8559 | 0.0004 |

**Kuzatuvlar**
- Boosting LogReg'dan ~0.010 AUC yuqori, har 5 fold'da ham.
- XGBoost va LightGBM farqi 0.0005 (4/5 fold'da XGBoost oldinda) — std (~0.003) dan ancha
  kichik, amalda teng. 4-bosqichda CV bo'yicha XGBoost tanlanadi.
- log1p LogReg'ga deyarli foyda bermadi (0.8555 → 0.8556): ehtimol 99-kvantilda qirqish
  dumlarni allaqachon cheklagan.
- LogReg: train≈val (overfit yo'q, lekin model sodda). LightGBM'da train−val eng katta.
- LogReg koeffitsientlari: `NumberOfTime30-59...` manfiy (−0.383) — mantiqqa zid, sababi
  `total_late` bilan multikollinearlik (koeffitsientlar "bo'linadi").

**O'rgandim**
- _(o'zim to'ldiraman)_

---

## 4-bosqich — Test baholash va SHAP (2026-12-05)

**Nima qilindi:** `notebooks/04_evaluation_shap.ipynb`. Test (30 000) birinchi va yagona marta
ishlatildi; model CV bo'yicha oldindan tanlangan (XGBoost).

**Test natijalari**
| Model | test AUC | Gini | KS | CV AUC | test−CV |
|---|---|---|---|---|---|
| XGBoost | 0.8703 | 0.7405 | 0.5839 | 0.8655 | +0.0048 |
| LightGBM | 0.8696 | 0.7391 | 0.5844 | 0.8650 | +0.0046 |
| LogReg | 0.8620 | 0.7240 | 0.5644 | 0.8555 | +0.0065 |
| LogReg + log1p | 0.8619 | 0.7237 | 0.5669 | 0.8556 | +0.0063 |

**Kuzatuvlar**
- Hamma modellar test'da CV'dan ~0.005 yuqori — bir xil yo'nalishda. Bu model yaxshilangani
  emas, test bo'lagi biroz "osonroq" chiqqani (CV fold'lari ham 0.8619–0.8704 oralig'ida edi).
  Modellar tartibi CV bilan bir xil.
- Dekil jadvali (XGBoost): eng xavfli 10% mijoz defoltlarning 55.1% ini, eng xavfli 20% —
  73.4% ini qamraydi. 10-dekilda defolt ulushi 36.8%, 1-dekilda 0.5%.
- KS chegarasi: XGBoost ≈ 0.062, LogReg ≈ 0.49 — `class_weight="balanced"` LogReg
  ehtimollarini yuqoriga siljitgan (tartib deyarli bir xil, shkala boshqa).
- SHAP (mean |SHAP|): RevUtil 0.744, total_late 0.699, age 0.219, OpenCreditLines 0.152,
  DebtRatio 0.136. `late_code_9x` kamdan-kam 1 bo'ladi (o'rtacha kichik), lekin 1 bo'lganda
  log-odds'ga taxminan +1..+1.8 qo'shadi.
- SHAP tekshiruvi: base + sum(SHAP) = model log-odds (max farq 8.6e-06).
- Misol A (p=0.924): total_late=15 (+2.46), RevUtil=1.067 (+1.28) — aniq signal.
  Misol B (p=0.0025, lekin defolt bo'lgan): RevUtil≈0, kechikish yo'q, yosh 75 — data'da
  hech qanday xavf belgisi yo'q. Model data'da bo'lmagan narsani (to'satdan ish yo'qotish,
  kasallik) ko'ra olmaydi.

**O'rgandim**
- _(o'zim to'ldiraman)_

---

## 5-bosqich — Yakun (2026-12-05)

**Nima qilindi:** `README.md` (muammo, data, yondashuv, natijalar, xulosalar, cheklovlar),
bu log tartibga keltirildi (mundarija, asosiy saboqlar, ochiq savollar ro'yxati).

**O'rgandim**
- _(o'zim to'ldiraman)_

---

## Ochiq tekshiruv savollari
Javoblarni shu yerga yozing (yoki chatda ayting).

**0 — Setup**
1. Nega `data/` `.gitignore` da? Kamida 2 sabab.
2. Versiya qotirilmasa, ML loyihasida qanday aniq muammo chiqadi?
3. MonthlyIncome medianasini split'dan oldin butun data'da hisoblasak, nima noto'g'ri bo'ladi?

**1 — EDA**
1. Income NaN'larda defolt pastroq. Flag'siz median bilan to'ldirsak, model nimani yo'qotadi?
2. RevUtil (1,2] da 40.1%, >10 da 7.05%. Nega >10 ni "eng xavfli" deyish xato?
3. 96/98 ni NaN / 0 / flag qilishning LogReg va XGBoost uchun oqibatlari?

**2 — Tozalash**
1. Cleaner'ni butun train'da bir marta fit qilib, keyin CV qilsak — natija qayerga siljiydi?
2. Nega RevUtil > 10 → median, lekin > 1.067 → qirqish? Ikki xil munosabat nega?
3. Nega `NumberOfDependents` uchun alohida "yo'q" flag'i kerak emas?

**3 — Modellar**
1. LogReg train≈val, LightGBM farqi 0.033 — bias/variance nuqtai nazaridan tushuntiring.
2. Nega modelni test bo'yicha emas, CV bo'yicha tanlash kerak?
3. "p > 20% bo'lsa rad et" qoidasida daraxt modellarga class_weight bermaslik nega muhim?

**4/5 — Baholash va SHAP** (savollar chatda berilgan)
