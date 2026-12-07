# Contributing

## Workflow

- `main` always runs: every change goes through a pull request, and `make lint test` must pass
  (CI runs both on every pull request).
- One branch per topic, named `<area>/<topic>`: `feat/`, `fix/`, `docs/`, `eda/`, `chore/`.
- Small pull requests, commit messages prefixed with `feat:`, `fix:`, `docs:`, `test:` or `chore:`.
- Reusable code goes in `src/hparis/` with a unit test in `tests/`; scripts and notebooks stay thin.
- Clear notebook outputs that show rows of the dataset before committing.

```bash
git switch -c feat/my-topic
make lint test
git push -u origin feat/my-topic   # then open a pull request
```

## Contest rules the code must keep following

The project was built under the Hi!ckathon 2026 rules. They still apply to this code:

- **No pretrained models.** No sentence-transformers, BERT or pretrained word vectors. Models
  trained from scratch are fine, and so are the `glove_mean_*` / `nrc_*` columns provided with the data.
- **No AutoML** (AutoGluon, H2O AutoML, auto-sklearn, FLAML, TPOT). `make test` checks
  `requirements.txt` for them.
- **No paid tools or APIs, no scraping.**
- **License header.** Every `.py` file starts with this header (`make test` checks it); in notebooks,
  put the same text in the first markdown cell:
  ```python
  # SPDX-License-Identifier: LGPL-3.0-or-later
  # The present code is developed during a contest called « HI!CKATHON » organized at the
  # request of HEC Paris and Institut Polytechnique de Paris, in the context of the
  # Hi ! PARIS Center.
  ```
- **Data.** Never commit the competition data, speech excerpts, model files or submissions
  (`.gitignore` covers the usual paths). Never attribute intentions or opinions to a named person from
  model output, and do not try to re-identify people.
