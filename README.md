# hparis — Hackathon Paris

Predict the **emotional tone** of parliamentary speeches:
`valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` (multi-output regression).

**Team:** 6 people · **Duration:** 2-day sprint → see [docs/SPRINT_PLAN.md](docs/SPRINT_PLAN.md)

## Quick start

```bash
git clone git@github.com:desire-del/hparis.git && cd hparis
make setup            # venv + dependencies
# put the raw files in data/raw/ (shared drive, NOT in git)
make parquet          # one-off CSV -> parquet conversion (fast loading)
make baseline         # CV + saves models/lgbm.joblib
make submit           # writes submissions/<model>_<timestamp>.csv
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

## Layout

```
src/hparis/       config · data · features · models · train · predict · evaluate
notebooks/        01_eda · 02_features · 03_models · 04_nlp   (name files <initials>_<topic>.ipynb)
scripts/          one-off utilities
tests/            smoke tests (run before every PR)
models/ submissions/ data/   (gitignored)
docs/             sprint plan · problem statement · data audit
```

## Git workflow
See [CONTRIBUTING.md](CONTRIBUTING.md). TL;DR: **all changes to `main` go through a Pull Request** — branch `<area>/<topic>`, small PRs, 1 review, `main` always runnable.
