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

**O'rgandim**
- _(o'zim to'ldiraman)_
