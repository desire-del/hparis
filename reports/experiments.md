# Experiment log

| Date | Who | Branch | Model | Features | CV mean_rmse | Valence RMSE | Arousal RMSE | Notes |
|---|---|---|---|---|---|---|---|---|
| | | | dummy | - | | | | baseline |

## Leaderboard (CCC, label-free candidates)

| Date | Who | Branch | File | Method | Scale (V; A) | CCC valence | CCC arousal | Notes |
|---|---|---|---|---|---|---|---|---|
| 28/11 | Desire | feat/affect-transfer | `m1_affect_20261128_1531.csv` | EmoBank teacher by sentence (EN) + LightGBM bridge on B/D/G/H (FR), FR spread = fidelity x EN (docs/AFFECT_TRANSFER.md) | 0.491 ± 0.083; 0.4591 ± 0.0566 | 0.43 | 0.34 | best arousal so far (textlex 0.16 at the same A scale); corr with textlex V 0.53, A 0.09 |
