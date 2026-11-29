# Experiment log

| Date | Who | Branch | Model | Features | CV mean_rmse | Valence RMSE | Arousal RMSE | Notes |
|---|---|---|---|---|---|---|---|---|
| | | | dummy | - | | | | baseline |

## Leaderboard (CCC, label-free candidates)

One line per submission. Fill the CCC columns from HFactory. The candidates of a same batch share the same
calibration, so their CCC differs only through the ranking ([docs/LEXIQUE_APPRIS.md](../docs/LEXIQUE_APPRIS.md)).

| Date | Who | Branch | File | Score | Calibration | CCC valence | CCC arousal | CCC mean | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 28/11 | Desire | feat/textlex | `nrc_raw_20261128_1235.csv` | NRC mean as provided (no NRC word: parliament mean) | NRC raw on test (V 0.564 ± 0.074, A 0.459 ± 0.057) | | | | batch 1, not submitted (limited submissions); uncalibrated std V 0.074, A 0.056 |
| 28/11 | Desire | feat/textlex | `shrink_20261128_1235.csv` | empirical-Bayes shrinkage to the parliament mean | same | | | | batch 1, not submitted (limited submissions); uncalibrated std V 0.025, A 0.021; corr with nrc_raw V 0.75, A 0.81 |
| 28/11 | Desire | feat/textlex | `textlex_20261128_1235.csv` | learned lexicon, original text, cross-fitted | same | 0.30 | 0.16 | 0.23 | batch 1, **submitted**; previous best submission was V 0.27 / A 0.16 (different method and calibration, so the gain mixes ranking and calibration); uncalibrated std V 0.057, A 0.042 |
| 28/11 | Desire | feat/mlar0 | `mlar0_20261128_1404.csv` | MLAR-0: textlex + GloVe seed axis + linguistic markers, factor weights from cross-family triads (docs/MLAR.md) | same as textlex | | | | not submitted yet; corr with textlex V 0.96, A 0.66; mainly tests the French arousal factor (GloVe axis weight 0.70) |

Affect-transfer candidates (merged from `feat/affect-transfer`, columns as logged there):

| Date | Who | Branch | File | Method | Scale (V; A) | CCC valence | CCC arousal | Notes |
|---|---|---|---|---|---|---|---|---|
| 28/11 | Desire | feat/affect-transfer | `m1_affect_20261128_1531.csv` | EmoBank teacher by sentence (EN) + LightGBM bridge on B/D/G/H (FR), FR spread = fidelity x EN (docs/AFFECT_TRANSFER.md) | 0.491 ± 0.083; 0.4591 ± 0.0566 | 0.43 | 0.34 | best arousal so far (textlex 0.16 at the same A scale); corr with textlex V 0.53, A 0.09 |

## Task 2 (contextual decomposition, no model trained on emotions)

| Date | Who | Branch | Analysis | Instruments | Main numbers | Notes |
|---|---|---|---|---|---|---|
| 29/11 | Desire | feat/task2-context | K = 10 GloVe topics (global) + K = 10 NMF topics per parliament; ridge additive context model, group Shapley R² (pooled OOF, text-grouped folds); symmetric shift-share; cross-fitted CED (docs/TASK2.md, `make task2`) | final, m1_affect, rank_xview, textlex, hmvat_T4 (existing test predictions) | arousal R² OOF 0.30 (topics 28 pts, parliament/year < 1); Commons arousal +0.43 SD, within-topic +0.36 (5/5 instruments); Congress +0.29, within +0.22 (4/5); Assemblée within +0.10 (5/5) | White Book: docs/WHITE_BOOK.md, reports/task2/white_book.pdf |
