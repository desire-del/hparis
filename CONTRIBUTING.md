# Contributing

## Team agreement (everyone, no exceptions)
> **All changes to `main` go through a Pull Request.** Never `git push` directly to `main`.

`main` is not technically protected (private repo, free plan), so this rule relies on all of us:
- `main` must always run: `make lint test` passes before every merge.
- Every PR gets **1 approval** (P1 by default) before merging. Nobody merges their own PR unreviewed.
- If someone pushes to `main` by mistake, tell P1 right away. Don't force-push to fix it.

## Branches
- One branch per task: `eda/<topic>`, `feat/<topic>`, `model/<topic>`, `nlp/<topic>`, `fix/<topic>`,
  `docs/<topic>`.

```bash
git checkout main && git pull
git checkout -b feat/date-features
# ... work ...
make lint test
git add -p && git commit -m "feat: add date features"
git push -u origin feat/date-features   # then open a PR
```

## Rules
- Small PRs (< 300 lines), 1 approval (P1 by default), rebase on `main` before merging.
- Notebooks: `<initials>_<topic>.ipynb` in your folder. Clear outputs before committing.
  Move reusable code into `src/hparis/` so others can use it.
- Never commit data, models, submissions or secrets (`.gitignore` handles most cases).
- Log each experiment in `reports/experiments.md`.
- Commit messages: `feat:`, `fix:`, `eda:`, `model:`, `docs:`, `chore:`.

## Contest rules (official: [docs/Reglement_Hickathon2026.pdf](docs/Reglement_Hickathon2026.pdf))
Breaking these rules disqualifies the **whole team**. Full checklist:
[SPRINT_PLAN.md](docs/SPRINT_PLAN.md#contest-rules-checklist).
- ❌ **No pretrained models.** No sentence-transformers, BERT or pretrained word vectors. Models
  trained from scratch on our data are fine. So are the provided `glove_mean_*` / `nrc_*` columns.
- ❌ **No AutoML**: AutoGluon, H2O AutoML, auto-sklearn, FLAML, TPOT. `make test` checks
  `requirements.txt` for them.
- ❌ **No paid tools, APIs, subscriptions or personal GPUs.** Gen-AI tools only in their free
  version. ❌ No scraping.
- **Python only.** Every new `.py` file starts with this header (`make test` checks it):
  ```python
  # SPDX-License-Identifier: LGPL-3.0-or-later
  # The present code is developed during a contest called « HI!CKATHON » organized at the
  # request of HEC Paris and Institut Polytechnique de Paris, in the context of the
  # Hi ! PARIS Center.
  ```
  In notebooks, put the same text in the first markdown cell.
- **Data ethics.** Never attribute intentions or opinions to a named person (e.g. an MP) from model
  output. Do not re-identify people or enrich the data with other personal data.
