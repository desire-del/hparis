# Unsupervised scoring and evaluation

There is no `y_train`: valence and arousal must be **estimated without labels**, and their
quality judged without a held-out truth. This branch only **adds** files; nothing existing
is modified.

## Methods (`src/hparis/lexicon.py`)
| Method | Idea | Fit |
|---|---|---|
| `nrc` | Mean NRC VAD score of the recognised words (`nrc_V_mean`, `nrc_A_mean`); 0.5 if none | nothing |
| `shrink` | Empirical-Bayes shrinkage towards the parliament mean: `(n·x + k·mu)/(n + k)`, n = recognised words, k estimated from the within/between-speech variances | moments on the train features, no label |

Why `shrink`: a quarter of the speeches have ≤ 5 NRC words, so their raw mean is very noisy.

## Evaluation, three levels
1. **Human reference** (`annotation.py`, [guide](ANNOTATION_GUIDE.md)): ~300 speeches stratified by
   parliament × length, 2 annotators each. Agreement = ICC(1,1), the ceiling any method can reach.
   Main metric = Spearman between each method and the mean human rating (scale-free).
2. **Label-free validity** (`validity.py`): convergent correlations with independent word-list
   signals, external criterion (arousal vs audience-reaction cues, which are excluded from
   inputs), discriminant checks (valence vs arousal, vs length), per-parliament summary.
3. **Robustness** (to come with text models): perturbation stability, transfer across parliaments.

The HFactory leaderboard, once available, will be the only check against the organisers'
targets: one submission per genuinely different idea, logged in `reports/experiments.md`.

## Commands
```bash
export PYTHONPATH=src                                     # or: pip install -e .
python -m hparis.unsup_fit                                # fit shrinkage on x_train_final
python -m hparis.validity --method shrink --name sample_x_test
python -m hparis.unsup_predict --method shrink            # full test -> submissions/
python -m hparis.unsup_predict --method shrink --nrows 10000   # live evaluation
python -m hparis.annotation make-batch --n 300 --annotators 6
python -m hparis.annotation score                         # once the sheets are filled
```

## Contest-rules check for this branch
| Rule (article) | Status |
|---|---|
| No pretrained model (7) | ✅ only provided NRC columns + statistics; GloVe columns excluded by team decision; `tests/test_no_pretrained.py` |
| No AutoML (7 ter) | ✅ none used, no new dependency |
| Python only (7) | ✅ |
| Licence header (10) | ✅ SPDX + HI!CKATHON header on every new `.py` file |
| Data stays private (7 bis, 13) | ✅ annotation sheets and submissions under gitignored paths; guide forbids pasting texts into external tools |
| No conclusion about a named person (7 bis) | ✅ items anonymised (`T0001`…), guide: rate the text, never the person |
| Do not rebuild test targets from sources (7 bis) | ✅ scores come only from the provided features |
| No scraping (7 ter) | ✅ |
