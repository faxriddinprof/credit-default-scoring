# credit-default-scoring

Kredit defolti ehtimolini bashorat qiluvchi ML skoring tahlili — "Give Me Some Credit" datasetida.
O'quv loyihasi: maqsad — har bir qadamni (EDA → tozalash → modellar → baholash → tushuntirish)
to'g'ri va tushunib bajarish. Barcha raqamlar bajarilgan notebook'lardan olingan.

## Muammo
Bank mijozning keyingi **2 yil ichida 90+ kun kechikishi** (`SeriousDlqin2yrs = 1`) ehtimolini
oldindan bilmoqchi. Kerak bo'lgani — mijozlarni xavf bo'yicha to'g'ri **tartiblash**
(kim xavfliroq), shuning uchun asosiy metrikalar ROC-AUC, Gini va KS.

## Data
- Kaggle "Give Me Some Credit" train qismi, [OpenML ID 45577](https://www.openml.org/d/45577) orqali olingan.
- 150 000 mijoz, 10 ta feature, target `SeriousDlqin2yrs`.
- Defolt ulushi **6.68%** (1:14 nomutanosiblik).
- Data repoga kiritilmagan (`data/` `.gitignore` da).

| Muammo (EDA) | Hajmi |
|---|---|
| MonthlyIncome yo'q | 29 731 (19.8%) — bu guruhda defolt **past**roq: 5.61% va 6.95% |
| NumberOfDependents yo'q | 3 924 — hammasida Income ham yo'q |
| Kechikish ustunlarida 96/98 kodi | 269 qator, defolt 54.7% |
| RevolvingUtilization > 10 (xato yozuv) | 241 qator, max 50 708 |
| DebtRatio | Income yo'q qatorlarda nisbat emas, summa ko'rinishida (mediana 1 159 va 0.296) |

## Yondashuv
1. **Split birinchi:** 80/20, stratified, `random_state=42` → train 120 000, test 30 000.
2. **Tozalash** — `src/features.py` dagi `CreditCleaner` (sklearn transformer, faqat train'da fit):
   - 96/98 → `late_code_9x` flag, ustunlar 0 ga;
   - `income_missing` flag; NaN → train median/moda;
   - RevUtil > 10 va age < 18 → median (xato yozuv);
   - RevUtil, DebtRatio, MonthlyIncome → train 99-kvantilida qirqish;
   - yangi feature'lar: `total_late` (jami kechikishlar), `income_per_person`.
3. **Modellar** — har biri `Pipeline(CreditCleaner → … → model)`, 5-fold stratified CV
   (tozalash har fold ichida qayta fit qilinadi):
   Logistic Regression (`class_weight="balanced"`), LogReg + log1p, XGBoost, LightGBM.
   Hyperparameter qidiruvi qilinmagan.
4. **Model tanlash CV bo'yicha**, keyin test'da bir marta baholash, SHAP bilan tushuntirish.

## Natijalar

| Model | CV AUC (5 fold) | Test AUC | Test Gini | Test KS |
|---|---|---|---|---|
| **XGBoost** | **0.8655 ± 0.0036** | **0.8703** | **0.7405** | 0.5839 |
| LightGBM | 0.8650 ± 0.0032 | 0.8696 | 0.7391 | 0.5844 |
| LogReg | 0.8555 ± 0.0039 | 0.8620 | 0.7240 | 0.5644 |
| LogReg + log1p | 0.8556 ± 0.0040 | 0.8619 | 0.7237 | 0.5669 |

XGBoost (test) — dekillar bo'yicha:

| Eng xavfli ulush | Ushlangan defoltlar |
|---|---|
| 10% | 55.1% (bu dekilda defolt ulushi 36.8%) |
| 20% | 73.4% |

SHAP (XGBoost, test, o'rtacha |SHAP|, log-odds): RevolvingUtilization 0.744, total_late 0.699,
age 0.219, NumberOfOpenCreditLines 0.152, DebtRatio 0.136.

Grafiklar: `figures/04_roc.png`, `figures/04_ks.png`, `figures/04_shap_summary.png`,
`figures/04_shap_case_A.png`, `figures/04_shap_case_B.png`.

## Xulosalar
- **Gradient boosting** LogReg'dan ~0.01 AUC yaxshiroq — 5 ta CV fold'ning hammasida.
  Sababi — chiziqli bo'lmagan bog'liqliklar (masalan, DebtRatio bo'yicha defolt monoton emas).
- **XGBoost va LightGBM amalda teng**: CV farqi 0.0005, fold'lar std'si ~0.003.
- **Eng kuchli signallar** — kredit kartadan foydalanish darajasi va o'tmishdagi kechikishlar;
  yosh oshgan sari xavf kamayadi.
- **"Anomaliya" ma'lumot beradi**: 96/98 kodi va daromad yo'qligi flag sifatida saqlandi.
- Test natijasi CV'dan barcha modellarda ~0.005 yuqori va modellar tartibi o'zgarmagan —
  CV bahosi ishonchli edi; farq test bo'lagining tasodifiy xususiyati.

## Cheklovlar
- **Faqat bitta tasodifiy split**, vaqt bo'yicha emas: real skoringda model kelajakdagi
  mijozlarda ishlaydi, data drift bu yerda baholanmagan.
- **Ehtimollar kalibrlanmagan.** LogReg `class_weight="balanced"` bilan ehtimollarni
  yuqoriga siljitgan (KS chegarasi ≈ 0.49, XGBoost'da ≈ 0.06). Ehtimolni to'g'ridan-to'g'ri
  qaror chegarasi sifatida ishlatish uchun kalibratsiya kerak.
- **DebtRatio ma'nosi aralash** (nisbat va summa); bu to'liq hal qilinmagan.
- **Hyperparameter qidiruvi qilinmagan** — natijalar standart parametrlarda.
- **Feature'lar cheklangan:** model data'da yo'q sabablarni (ish yo'qotish, kasallik) ko'rmaydi —
  `figures/04_shap_case_B.png` dagi defolt bo'lgan mijozga model 0.25% ehtimol bergan.
- **Fairness tahlil qilinmagan**: `age` kuchli feature; real kreditlashda yosh bo'yicha
  diskriminatsiya qonuniy cheklovlarga duch kelishi mumkin.
- Takroriy qatorlar (609) o'chirilmagan — ular bo'sh profilli turli mijozlar deb taxmin qilindi.

## Qanday ishga tushirish
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp (xgboost/lightgbm uchun)
# data/cs-training.csv ni joylashtiring (Kaggle yoki OpenML 45577)
cd notebooks
for nb in 01_eda 02_features 03_models 04_evaluation_shap; do
  jupyter nbconvert --to notebook --execute --inplace $nb.ipynb
done
```
`02` `data/train.csv` va `data/test.csv` ni yaratadi, `03` `models/*.joblib` ni saqlaydi.

## Tuzilma
```
├── notebooks/01_eda.ipynb             # EDA
├── notebooks/02_features.ipynb        # split, tozalash, feature'lar
├── notebooks/03_models.ipynb          # 4 model, 5-fold CV
├── notebooks/04_evaluation_shap.ipynb # test metrikalari, ROC, KS, SHAP
├── src/features.py                    # CreditCleaner
├── figures/                           # grafiklar
├── LEARNING_LOG.md                    # har bosqich yozuvlari
└── requirements.txt
```
