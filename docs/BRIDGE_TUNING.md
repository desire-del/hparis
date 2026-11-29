# Réglage du pont français (`hparis.bridge`) - N4

Journal des expériences d’optimisation du pont français (`FrenchBridge`, apprentissage sur discours anglais du professeur `ensemble_v6.joblib` vers les colonnes partagées par axe : 74 colonnes en valence, 47 en arousal).

## Protocole
- Échantillon anglais mis en cache dans `%TEMP%\hparis_bridge_cache_50k.joblib` : 50 000 discours (25 000 `uk_commons`, 25 000 `us_congress`), lus par morceaux de 50 000 lignes (`usecols`).
- Validation croisée à 3 plis groupée par séance (`hparis.groups.group_folds`).
- Critère principal : fidélité hors pli (corrélation de Pearson *r* avec le professeur anglais) par axe.
- Critère secondaire : `hparis.validity.run_checks` sur les discours français de `data/raw/sample_x_test.csv` (AUC réactions, corrélation `|rho|` avec la longueur `log_n_words`).

## 1. Screening sur 15 000 discours (3 plis)

| Configuration | Fidélité V | Temps V | Fidélité A | Temps A |
|---|---|---|---|---|
| `baseline_l31_n400` | 0,9143 | 3,0 s | 0,7036 | 2,5 s |
| `l63_lr05_n500` | 0,9134 | 7,0 s | 0,7011 | 6,3 s |
| `l63_lr03_n800` | 0,9147 | 11,2 s | 0,7036 | 9,1 s |
| `l95_lr03_n800_mc30` | 0,9147 | 15,2 s | 0,7006 | 22,0 s |
| `l63_mc80_reg15` | 0,9150 | 11,1 s | 0,7066 | 10,1 s |
| `l63_col06_reg10` | **0,9155** | 11,6 s | 0,7050 | 10,1 s |
| `l63_col10_mc30` | 0,9141 | 13,0 s | 0,7013 | 11,3 s |
| `ridge_alpha=10` | 0,8544 | 0,3 s | 0,6939 | 0,2 s |
| `ridge_alpha=100` | 0,8541 | 0,3 s | 0,6938 | 0,2 s |
| `ridge_alpha=1000` | 0,8499 | 0,3 s | 0,6918 | 0,2 s |
| `blend(l63+ridge100)` | 0,9047 | 13,4 s | **0,7446** | 11,0 s |

Constat clé : `Ridge` dégrade la valence (0,854 vs 0,915), mais la moyenne 50/50 `LightGBM + Ridge` fait bondir l’arousal de **0,7036 à 0,7446** (+0,041) sur 15k.

## 2. Taille d’échantillon et validité FR (`sample_x_test.csv`)

Paramètres par axe :
- Valence (`LGB` seul) : `num_leaves=63`, `learning_rate=0,03`, `n_estimators=800`, `min_child_samples=50`, `colsample_bytree=0,6`, `reg_lambda=10,0`.
- Arousal (`50 % LGB + 50 % Ridge(alpha=100)`) : `num_leaves=63`, `learning_rate=0,03`, `n_estimators=800`, `min_child_samples=80`, `colsample_bytree=0,7`, `reg_lambda=15,0`, `reg_alpha=1,0`.

| Config & Taille | Fidélité V | Fidélité A | Temps fit | AUC réactions FR | A~longueur FR | V~longueur FR | Checks FR |
|---|---|---|---|---|---|---|---|
| `baseline_30k` | 0,9204 | 0,7383 | 11,2 s | 0,524 | 0,033 | 0,166 | 12/12 |
| `lgb_axis_30k` | 0,9226 | 0,7362 | 37,2 s | 0,614 | 0,263 | 0,167 | 12/12 |
| `blendA_15k` | 0,9155 | 0,7442 | 29,5 s | 0,530 | 0,008 | 0,168 | 12/12 |
| `blendA_30k` | 0,9226 | 0,7594 | 40,0 s | 0,530 | 0,026 | 0,167 | 12/12 |
| **`blendA_50k`** | **0,9244** | **0,7661** | 52,3 s | **0,530** | **0,034** | 0,174 | **12/12** |
| `blendA_fast50k` (`l31_n600`) | 0,9244 | 0,7626 | 39,0 s | 0,528 | 0,035 | 0,174 | 12/12 |

Le mélange `LGB + Ridge` en arousal corrige aussi le biais de longueur (`A~longueur = 0,034` contre `0,263` pour LGBM seul réglé).

## 3. Stabilité sur 3 graines (30k, `blendA`)
- `seed=42` : V = 0,9226 | A = 0,7592
- `seed=43` : V = 0,9225 | A = 0,7597
- `seed=44` : V = 0,9224 | A = 0,7594

Écart maximal : 0,0002 en valence et 0,0005 en arousal.

## Configuration retenue et intégration
Intégrée par défaut dans `src/hparis/bridge.py` (`LGB_PARAMS_BY_TARGET`, `ridge_blend_targets=(AROUSAL,)`, `ridge_alpha=100.0`).
Pour réentraîner l’ensemble complet avec cette configuration (50 000 discours anglais) :
```bash
PYTHONPATH=src python -m hparis.ensemble_fit --v6 --bridge-per-source 25000 --out models/ensemble_v6.joblib
```
