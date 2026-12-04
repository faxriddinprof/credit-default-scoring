# CLAUDE.md — credit-default-scoring

## Loyiha haqida
Kredit defolti uchun ML skoring tahlili. O'quv va portfolio loyihasi.
- Dataset: Kaggle "Give Me Some Credit" — `data/cs-training.csv`
  (manba: OpenML ID 45577 — Kaggle train qismining nusxasi; o'qish:
  `pd.read_csv("data/cs-training.csv", index_col=0)`)
- Target: `SeriousDlqin2yrs` (1 = 2 yil ichida 90+ kun kechikish)
- Maqsad: foydalanuvchi ML engineering bilimini oshiradi. Tahlil haqiqiy va ishonchli
  bo'lishi, foydalanuvchi har bir qadamni to'liq tushunishi kerak. Ko'rgazma uchun emas,
  o'rganish uchun.

## Qoidalar (majburiy)
1. **Bosqichma-bosqich ishlash.** Bitta bosqichni bajar, to'xta, tushuntir. Foydalanuvchi
   "keyingisi" demaguncha keyingi bosqichga o'tma.
2. **Har bosqich oxirida:**
   - (a) nima qilding va NEGA;
   - (b) natijalar nimani anglatadi;
   - (c) 3 ta tekshiruv savoli ber va javobni kut;
   - (d) `LEARNING_LOG.md` ga qisqa yozuv qo'sh.
3. **Faqat asosiy narsalar.** API, Docker, MLflow, katta hyperparameter qidiruvi,
   deep learning, murakkab pipeline — YO'Q.
4. **Kod qisqa va o'qiladigan bo'laklarda**, har bir bo'lakda nima qilayotgani izohlanadi.
   Har bir notebook'da **"Mening xulosalarim:"** degan bo'sh markdown katak qoldiriladi —
   xulosani foydalanuvchi o'zi yozadi, uni to'ldirma.
5. **Data leakage'dan qochish:**
   - train/test split har qanday `fit` dan OLDIN;
   - `stratify=y`, `random_state=42`;
   - imputatsiya, outlier chegaralari va scaling faqat train'da fit qilinadi,
     test'ga faqat `transform` qo'llanadi.
6. **Hech qachon taxminiy yoki o'ylab topilgan natija yozma.** Har bir raqam kodni ishga
   tushirib olingan bo'lishi kerak (notebook'lar bajarilgan holda saqlanadi).
7. Bu qoidalar shu faylda saqlanadi.

## Bosqichlar
0. **Setup:** papka tuzilmasi, `requirements.txt`, `.gitignore` (`data/` ichida).
1. **EDA** (`notebooks/01_eda.ipynb`): shakl, yo'qolgan qiymatlar, defolt ulushi,
   outlier'lar (age, DebtRatio, RevolvingUtilizationOfUnsecuredLines, MonthlyIncome),
   target bilan bog'liqlik.
2. **Tozalash va feature'lar** (`notebooks/02_features.ipynb`): split, yo'qolgan
   qiymatlar (MonthlyIncome, NumberOfDependents), outlier qirqish, kechikish
   ustunlaridagi 96/98 anomaliyasi, 2-3 ta mantiqli yangi feature.
3. **Modellar** (`notebooks/03_models.ipynb`): baseline Logistic Regression
   (`class_weight`), XGBoost, LightGBM, cross-validation bilan solishtirish.
4. **Baholash va SHAP** (`notebooks/04_evaluation_shap.ipynb`): test'da ROC-AUC,
   Gini (2*AUC-1), KS, ROC egri chizig'i, KS grafigi, eng yaxshi model uchun SHAP
   summary va 1-2 ta yakka misol.
5. **Yakun:** `README.md` (muammo, data, yondashuv, natijalar jadvali, xulosalar,
   cheklovlar) va `LEARNING_LOG.md` ni tartibga keltirish.

## Papka tuzilmasi
```
credit-default-scoring/
├── CLAUDE.md
├── LEARNING_LOG.md
├── README.md            # 5-bosqichda
├── requirements.txt
├── .gitignore
├── data/                # cs-training.csv, train.csv, test.csv (git'ga kirmaydi)
├── src/features.py      # CreditCleaner: fit faqat train'da (CV ichida ham)
├── models/              # 03 da saqlangan *.joblib pipeline'lar (git'ga kirmaydi)
├── notebooks/           # 01..04 notebook'lar
└── figures/             # saqlangan grafiklar
```

## Muhit
- Virtual muhit: `.venv` (`source .venv/bin/activate`)
- Notebook'larni ishga tushirish: `jupyter notebook` yoki
  `jupyter nbconvert --to notebook --execute --inplace notebooks/<nom>.ipynb`
- Til: tushuntirishlar va izohlar o'zbek tilida.
