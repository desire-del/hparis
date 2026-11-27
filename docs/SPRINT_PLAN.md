# 2-day sprint plan — 6 people

> 📜 **Official rules: [Reglement_Hickathon2026.pdf](Reglement_Hickathon2026.pdf).** Breaking them
> disqualifies the **whole team**. See the [contest rules checklist](#contest-rules-checklist) below.

**Key dates (Paris time)**
- Day 1 = Sat 28 Nov · Day 2 = Sun 29 Nov.
- ⏰ **All 4 deliverables are due before Sun 29 Nov 18:00.** We submit them by **17:30** to keep a buffer.
- The finalists are announced around 20:00 that evening.
- The finalists defend the mockup and video on **Mon 30 Nov at 18:00**.

## Deliverables (Art. 7: if one is missing, the team is disqualified)

| # | Deliverable | Format | Owner |
|---|---|---|---|
| 1 | **Model project** + predictions on the HFactory leaderboard | Python only: `.py` / `.ipynb` | P1 (+ P4, P5) |
| 2 | **Methodology document**: approach, method, **limits and biases**, team organisation, valorisation plan | `.pdf`, `.pptx` or `.docx` | P6 (+ P2) |
| 3 | **Clickable mockup** of the tool or service built from our results | Figma or web link, online until the jury has finished deliberating, or a `.html` file | P2 (+ P3) |
| 4 | **Pitch video**, 2:30 to 3:00 | One recording of an oral pitch, **no editing**; speakers visible while they talk. Visual support allowed | All |

## Roles

| # | Role | Owns | Main files |
|---|---|---|---|
| P1 | **Lead / integrator** | `main` branch, PR reviews, merges, final pipeline, deliverable 1 | `train.py`, `predict.py` |
| P2 | **Data & EDA → mockup** | load/clean data, target analysis, splits, leakage check; then the clickable mockup | `data.py`, `notebooks/01_eda` |
| P3 | **Feature engineering** | new features (date, source, themes dictionary, interactions) | `features.py`, `notebooks/02_features` |
| P4 | **Tabular models** | LightGBM / XGBoost / CatBoost, manual tuning (**no AutoML**) | `models.py`, `notebooks/03_models` |
| P5 | **NLP models** | TF-IDF + Ridge, n-grams, embeddings **trained from scratch** on `clean_text` (**no pretrained models**) | `notebooks/04_nlp`, `models.py` |
| P6 | **Evaluation, ensembling & methodology** | metric, CV protocol, blending, submissions, methodology document (deliverable 2) | `evaluate.py`, `reports/` |

Pairs that help each other: P2 ↔ P3 · P4 ↔ P5 · P1 ↔ P6

## Day 1 (Sat 28 Nov): understand the data and get a baseline

| Time | Goal | Who |
|---|---|---|
| 09:00–09:30 | Kick-off: read the challenge and the **rules**, agree on the metric, assign roles | All |
| 09:30–10:30 | Setup (`make setup`, data on everyone's machine, `make parquet`) | All (P1 helps) |
| 10:30–12:30 | EDA: target distribution, sources, dates, missing values | P2, P6 |
|  | First **end-to-end baseline** (dummy → ridge → submission) | P1, P4 |
|  | Read the features dictionary, list feature ideas | P3, P5 |
| 13:30–17:00 | LightGBM baseline + CV, TF-IDF baseline, first new features | P3, P4, P5 |
|  | Fixed CV protocol + scoring + first submission | P6 |
| 17:00–17:30 | **Sync**: CV leaderboard, what to keep for Day 2, **pick the use case for the mockup and pitch** | All |
| 17:30–18:30 | Mockup wireframe; outline of the methodology document | P2, P6 |

✅ Day 1 milestone: 1 valid submission, a reproducible CV score in `main`, and the use case chosen.

## Day 2 (Sun 29 Nov): improve, deliver, submit before 18:00

| Time | Goal | Who |
|---|---|---|
| 09:00–09:15 | Stand-up | All |
| 09:15–13:00 | Feature iteration, model tuning, text models (no pretrained) | P3, P4, P5 |
|  | Out-of-fold predictions saved per model → blending | P6 |
|  | Clickable mockup (deliverable 3) | P2 (+ P3 from 11:00) |
|  | Merge, clean up, keep `main` runnable | P1 |
| 13:30–15:00 | Final ensemble + final leaderboard submission | P1, P4, P6 |
|  | Methodology document: limits, **biases**, team organisation, valorisation (deliverable 2) | P6, P5 |
|  | Pitch script + visual support | P2, P3 |
| 15:00 | **Code freeze**: tag `v1.0`, check the licence headers | P1 |
| 15:00–16:30 | Rehearse, then **record the video** in one take (2:30–3:00, no editing) | All |
| 16:30–17:30 | Final checks and **upload all 4 deliverables** | P1, P6 |
| 18:00 | ⛔ Hard deadline | — |

## Contest rules checklist

| Area | Rule (article) |
|---|---|
| Models (7) | ❌ **No pretrained models**: no sentence-transformers, BERT, pretrained GloVe/word2vec computed by us. The provided `glove_mean_*` / `nrc_*` columns are part of the dataset and can be used. |
| AutoML (7 ter) | ❌ AutoGluon, H2O AutoML, auto-sklearn, FLAML, TPOT, plus any list given at kickoff. Check with the organisers before using a hyperparameter tuner such as Optuna. |
| Tools (7 ter) | ❌ No paid tools, APIs, subscriptions, credits or personal GPUs. Gen-AI tools only in their **free** version, or the ones the organisers provide. ❌ No scraping. |
| Language (7) | Python only (`.py`, `.ipynb`). |
| Data (7 bis) | Use the data only for the contest. Do not share it. Do not re-identify people or cross the data with other personal data. Do not try to rebuild the test targets. |
| Ethics (7 bis) | Never attribute intentions, opinions or behaviour to a **named person** from model outputs, including in the pitch and mockup. Results are experimental only. |
| Licence (10) | Code is published as open source (LGPL v3). Every file carries the HI!CKATHON header (see CONTRIBUTING.md). |
| End of contest (7 bis, 13) | Delete the dataset and all confidential information. Do not keep copies. |

## Rituals
- **All changes to `main` go through a Pull Request** (see CONTRIBUTING.md).
- Stand-ups at 09:00, 13:30, 17:00 (10 min max): done / doing / blocked.
- Every experiment → 1 line in `reports/experiments.md` (who, model, features, CV score).
- Never push big files: data, models and submissions stay out of git.
