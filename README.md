# hparis — Hackathon Paris

Predict the **emotional tone** of parliamentary speeches:
`valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` (multi-output regression).

**Team:** 6 people · **Duration:** 2-day sprint → see [docs/SPRINT_PLAN.md](docs/SPRINT_PLAN.md)

> 📜 **Contest rules:** [docs/Reglement_Hickathon2026.pdf](docs/Reglement_Hickathon2026.pdf). Read the
> [checklist](docs/SPRINT_PLAN.md#contest-rules-checklist) before you code. ❌ No pretrained models,
> ❌ no AutoML, ❌ no paid tools or APIs, ❌ no scraping. **All 4 deliverables are due before Sun 29 Nov 18:00.**

## Quick start

```bash
git clone git@github.com:desire-del/hparis.git && cd hparis
make setup            # venv + dependencies
# put the raw files in data/raw/ (shared drive, NOT in git)
make parquet          # one-off CSV -> parquet conversion (fast loading)
make preprocess       # one-off: adds the columns below -> data/processed/*_prep.parquet
make submissions3     # 3 label-free candidates, same calibration (docs/LEXIQUE_APPRIS.md)
make mlar0            # multi-view latent model, diagnostics + 1 candidate (docs/MLAR.md)
make hmvat-prepare    # HMVAT: label-free multi-view Transformer, from scratch, CPU (docs/HMVAT.md)
make hmvat-t3         #   tabular variant (its phases also give T1, T2); hmvat-t4 / hmvat-t5 add text
make task2            # Task 2: topics, contextual decomposition, robustness, White Book (docs/TASK2.md)
make baseline         # CV + saves models/lgbm.joblib
make submit           # writes submissions/<model>_<timestamp>.csv
make emobank affect   # best label-free candidate so far (CCC V 0.43, A 0.34): docs/AFFECT_TRANSFER.md
```

## Data (`data/raw/`, gitignored: ~3.7 GB)

| File | Content |
|---|---|
| `x_train_final.csv` | train set: `id`, `clean_text`, `date`, `source` + ~214 engineered features |
| `x_test_final.csv` | test set (same columns) |
| `y_test_zero.csv` | submission template (`id`, valence, arousal) |
| `x_Italia.csv` | extra Italian corpus (no `id`/`source`) |
| `sample_x_test.*` | 10k-row sample **of train** (not test!) for quick tests |
| `Features_dictionary_EN_FR.xlsx` | feature descriptions |
| `dictionnaire_thematiques_parlement.xlsx` | parliamentary themes dictionary |

> ⚠️ The **train targets** (`y_train`) are **not in the official package** (both archives checked). Ask the
> organisers, then set the path in `src/hparis/config.py`.

📊 **Before modelling, read [docs/PROBLEM.md](docs/PROBLEM.md) (problem statement) and
[docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) (data audit).** Key point: cross-validation must be grouped by
text (`hparis.cv.make_folds`), like the official split.

Feature families: `log_n_*` / punctuation (style), `nrc_V/A/D_*` (emotion lexicon),
`glove_mean_*` (embeddings), `native_*` / `en_*` (rhetoric), `ctx_*` (contextual emotion).

## Preprocessing (`make preprocess`)
Load the result with `load(config.TRAIN_PREP)` (same for `TEST_PREP` and `ITALIA_PREP`). Nothing is removed and
no provided value is changed: the columns below are **added**. Full documentation (in French: why each step, rules,
figures, how to use the flags): [docs/PREPROCESSING.md](docs/PREPROCESSING.md).

| Column(s) | Meaning |
|---|---|
| `year`, `date_parsed`, `date_valid` | year always readable; strict date, `NaT` for the 6 dates with month `00` |
| `lang` | `fr` (Assemblée, Sénat), `en` (Commons, Congress), `it` (Italia, which also gets `source="italia"`) |
| `nrc_n_hits`, `nrc_no_hit` | number of NRC words; 1 when there is none, so all `nrc_*` stats are the **0.5 fallback, not a neutral score** |
| `ctx_no_negative_word`, `ctx_no_positive_word`, `ctx_no_negation_scope`, `ctx_no_exclamation`, `ctx_no_question` | same idea for the `ctx_*` columns that fall back to 0.5 (rules in `hparis.preprocess.DEFAULT_RULES`, checked on every row; for `!` / `?`, the few real values from the English translation are kept unflagged) |
| `text_norm`, `n_copies`, `n_copies_norm`, `is_formula` | lowercased text without punctuation; copies over train + test (exact, normalised); 1 for texts repeated ≥ 100 times |

- `hparis.preprocess.mask_defaults(df)` turns the flagged 0.5 fallbacks into `NaN` (for models that handle missing values).
- `hparis.columns.allowed_numeric_columns(df)` lists the allowed model inputs: no audience reactions, no duplicate column (team decision). The provided GloVe columns are allowed since 28/11.

## Layout

```
src/hparis/       config · data · features · models · train · predict · evaluate
notebooks/        01_eda · 02_features · 03_models · 04_nlp   (name files <initials>_<topic>.ipynb)
scripts/          one-off utilities
tests/            smoke tests (run before every PR)
models/ submissions/ data/   (gitignored)
docs/             sprint plan · problem statement · data audit · preprocessing · learned lexicon · MLAR · HMVAT
configs/          hmvat.toml (HMVAT configuration and ablation variants)
```

## Git workflow
See [CONTRIBUTING.md](CONTRIBUTING.md). TL;DR: **all changes to `main` go through a Pull Request** — branch `<area>/<topic>`, small PRs, 1 review, `main` always runnable.

## Licence
The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

Released under the **GNU LGPL v3 or later** ([COPYING.LESSER](COPYING.LESSER), which extends
[COPYING](COPYING)), as required by Art. 10 of the contest rules. The dataset is **not** covered by this
licence and must never be committed or redistributed.
