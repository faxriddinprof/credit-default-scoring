"""Tozalash va feature yaratish.

CreditCleaner — sklearn transformer: hamma statistikalar (median, kvantil) faqat
`fit` da, ya'ni TRAIN ma'lumotidan o'rganiladi. `transform` ularni o'zgartirmaydi,
faqat qo'llaydi. Shu sababli test (yoki CV'dagi validation fold) hech qachon
tozalash parametrlariga ta'sir qilmaydi -> data leakage yo'q.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

TARGET = "SeriousDlqin2yrs"
REVUTIL = "RevolvingUtilizationOfUnsecuredLines"
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
CLIP_COLS = [REVUTIL, "DebtRatio", "MonthlyIncome"]   # yuqoridan qirqiladigan ustunlar
MEDIAN_COLS = ["MonthlyIncome", REVUTIL, "age"]       # NaN -> train median


class CreditCleaner(BaseEstimator, TransformerMixin):
    """
    Parametrlar
    ----------
    clip_q : yuqori qirqish kvantili (train'dan hisoblanadi)
    revutil_error : RevolvingUtil shundan katta bo'lsa — xato yozuv deb hisoblanadi
    min_age : shundan kichik yosh — xato yozuv
    """

    def __init__(self, clip_q=0.99, revutil_error=10.0, min_age=18):
        self.clip_q = clip_q
        self.revutil_error = revutil_error
        self.min_age = min_age

    # --- 1-qadam: qoidaga asoslangan tuzatishlar (hech narsa o'rganilmaydi) ---
    def _rule_fixes(self, X):
        X = X.copy()
        # 96/98 — kechikish soni emas, maxsus kod. Avval flag, keyin 0 ga almashtiramiz,
        # shunda signal (54% defolt) flag ustunida saqlanadi, son ustunlari esa buzilmaydi.
        is_9x = X[LATE_COLS].isin([96, 98]).any(axis=1)
        X["late_code_9x"] = is_9x.astype(int)
        X.loc[is_9x, LATE_COLS] = 0
        # Daromad yo'qligi tasodifiy emas (EDA: defolt 5.61% va 6.95%) -> flag
        X["income_missing"] = X["MonthlyIncome"].isna().astype(int)
        # Mantiqan imkonsiz qiymatlar -> NaN (keyin median bilan to'ldiriladi)
        X.loc[X[REVUTIL] > self.revutil_error, REVUTIL] = np.nan
        X.loc[X["age"] < self.min_age, "age"] = np.nan
        return X

    # --- 2-qadam: NaN'larni o'rganilgan qiymatlar bilan to'ldirish ---
    def _impute(self, X):
        X = X.copy()
        for c in MEDIAN_COLS:
            X[c] = X[c].fillna(self.medians_[c])
        X["NumberOfDependents"] = X["NumberOfDependents"].fillna(self.dependents_fill_)
        return X

    def fit(self, X, y=None):
        Xr = self._rule_fixes(X)
        # Medianlar va moda — faqat shu (train) ma'lumotdan
        self.medians_ = {c: float(Xr[c].median()) for c in MEDIAN_COLS}
        self.dependents_fill_ = float(Xr["NumberOfDependents"].mode()[0])
        # Qirqish chegaralari — imputatsiyadan keyingi train taqsimotidan
        Xi = self._impute(Xr)
        self.upper_ = {c: float(Xi[c].quantile(self.clip_q)) for c in CLIP_COLS}
        return self

    def transform(self, X):
        check_is_fitted(self, "upper_")
        X = self._impute(self._rule_fixes(X))
        # --- 3-qadam: yuqori dumlarni qirqish (winsorize) ---
        for c in CLIP_COLS:
            X[c] = X[c].clip(upper=self.upper_[c])
        # --- 4-qadam: yangi feature'lar ---
        # Jami kechikishlar soni: uchta ustunni bitta "kechikish tarixi" signaliga jamlaydi
        X["total_late"] = X[LATE_COLS].sum(axis=1)
        # Oila a'zosiga to'g'ri keladigan daromad: bir xil daromad katta oilada kamroq "bo'sh pul"
        X["income_per_person"] = X["MonthlyIncome"] / (X["NumberOfDependents"] + 1)
        return X
