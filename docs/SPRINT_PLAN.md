# 2-day sprint plan — 6 people

## Roles

| # | Role | Owns | Main files |
|---|---|---|---|
| P1 | **Lead / integrator** | `main` branch, PR reviews, merges, final pipeline | `train.py`, `predict.py` |
| P2 | **Data & EDA** | load/clean data, target analysis, splits, leakage check | `data.py`, `notebooks/01_eda` |
| P3 | **Feature engineering** | new features (date, source, themes dictionary, interactions) | `features.py`, `notebooks/02_features` |
| P4 | **Tabular models** | LightGBM / XGBoost / CatBoost, tuning | `models.py`, `notebooks/03_models` |
| P5 | **NLP models** | TF-IDF + Ridge, sentence embeddings / transformer on `clean_text` | `notebooks/04_nlp`, `models.py` |
| P6 | **Evaluation, ensembling & pitch** | metric, CV protocol, blending, submissions, slides | `evaluate.py`, `reports/` |

Pairs that help each other: P2 ↔ P3 · P4 ↔ P5 · P1 ↔ P6

## Day 1 — understand & get a baseline

| Time | Goal | Who |
|---|---|---|
| 09:00–09:30 | Kick-off: read the challenge, agree on the metric, assign roles | All |
| 09:30–10:30 | Setup (`make setup`, data on everyone's machine, `make parquet`) | All (P1 helps) |
| 10:30–12:30 | EDA: target distribution, sources, dates, missing values | P2, P6 |
|  | First **end-to-end baseline** (dummy → ridge → submission) | P1, P4 |
|  | Read the features dictionary, list feature ideas | P3, P5 |
| 13:30–17:00 | LightGBM baseline + CV, TF-IDF baseline, first new features | P3, P4, P5 |
|  | Fixed CV protocol + scoring + first submission | P6 |
| 17:00–17:30 | **Sync**: CV leaderboard, choose what to keep for Day 2 | All |

✅ Day 1 milestone: 1 valid submission + reproducible CV score in `main`.

## Day 2 — improve, ensemble, present

| Time | Goal | Who |
|---|---|---|
| 09:00–09:15 | Stand-up | All |
| 09:15–13:00 | Feature iteration · model tuning · text embeddings | P3, P4, P5 |
|  | Out-of-fold predictions saved per model → blending | P6 |
|  | Merge, clean up, keep `main` runnable | P1 |
| 14:00–15:30 | Final ensemble + final submission | P1, P4, P6 |
| 14:00–16:00 | Slides + demo: problem, approach, results, insights | P2, P6 (+ all) |
| 16:00 | **Code freeze** — tag `v1.0` | P1 |
| 16:00–17:00 | Rehearse pitch | All |

## Rituals
- **All changes to `main` go through a Pull Request** (see CONTRIBUTING.md).
- Stand-ups at 09:00, 13:30, 17:00 (10 min max): done / doing / blocked.
- Every experiment → 1 line in `reports/experiments.md` (who, model, features, CV score).
- Never push big files: data, models and submissions stay out of git.
