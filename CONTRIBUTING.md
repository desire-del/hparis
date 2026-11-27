# Contributing

## Team agreement (everyone, no exceptions)
> **All changes to `main` go through a Pull Request.** Never `git push` directly to `main`.

`main` is not technically protected (private repo, free plan), so this rule relies on all of us:
- `main` must always run: `make lint test` passes before every merge.
- Every PR gets **1 approval** (P1 by default) before merging. Nobody merges their own PR unreviewed.
- If someone pushes to `main` by mistake, tell P1 right away. Don't force-push to fix it.

## Branches
- One branch per task: `eda/<topic>`, `feat/<topic>`, `model/<topic>`, `nlp/<topic>`, `fix/<topic>`.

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
