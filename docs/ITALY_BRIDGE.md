# Pont anglais -> italien (`x_Italia.csv`)

## 1. Démarche et colonnes disponibles

Le fichier `data/raw/x_Italia.csv` contient 438 394 discours parlementaires italiens (période 2006-04-28 à 2022-09-28, 216 colonnes), sans colonne `id` ni `source`. Par défaut, `_language(df)` classe ces lignes dans la route `"other"` du `MetaStack`, qui n’utilise que les colonnes NRC.

L’inspection de l’en-tête de `x_Italia.csv` montre que **100 % des colonnes du pont** appris par `FrenchBridge` (`models/ensemble_v6.joblib`) sont présentes, car elles ont été calculées sur la traduction anglaise des discours italiens (ou directement sur le texte natif pour `native_*` hors réactions) :
- Valence : 74 / 74 colonnes présentes (`missing: []`)
- Arousal : 47 / 47 colonnes présentes (`missing: []`)
- Total : 103 colonnes uniques (`nrc_*`, `en_*`, `ctx_*`, `native_*` non réactionnelles ; `glove_mean_*` exclu).
- Colonnes de réaction présentes pour la validation externe (jamais en entrée) : `interruption_cue_present`, `native_applause_cue`, `native_laughter_cue`, `native_interruption_cue`, `native_bracketed_stage_density`, `native_square_bracket_density`.

Le pont `FrenchBridge` (appris sur l’anglais dans `ensemble_v6.joblib`, fidélité OOF `0.9195` en valence et `0.7614` en arousal) est appliqué tel quel à l’italien avec la même règle de dispersion (`r x std(teacher)`).

## 2. Mesures avant / après (échantillon de 29 811 discours italiens)

Mesures obtenues via `python -m hparis.italy --model models/ensemble_v6.joblib --nrows 30000` sur un échantillon uniforme par morceaux de `x_Italia.csv`.

### Validité sans étiquettes (`validity.run_checks`)

| Contrôle | Avant (NRC seule) | Après (Pont) | Cible |
|---|---|---|---|
| `en_positive_frame_density` (V) | 0.0865 | 0.1417 | > 0 |
| `en_thanks_density` (V) | 0.1748 | 0.2031 | > 0 |
| `en_cooperation_density` (V) | 0.0262 | 0.0460 | > 0 |
| `en_negative_frame_density` (V) | -0.1381 | -0.1491 | < 0 |
| `en_confrontation_density` (V) | -0.0784 | -0.0819 | < 0 |
| `exclamation_density` (A) | 0.0226 | 0.3539 | > 0 |
| `en_emphasis_density` (A) | 0.0539 | 0.2394 | > 0 |
| `en_intensifier_density` (A) | 0.0561 | 0.2894 | > 0 |
| AUC réactions (7 734 discours) | 0.5891 | 0.6639 | > 0.5 |
| `valence vs arousal` | -0.0235 | 0.1819 | \|rho\| < 0.5 |
| `valence vs log_n_words` | -0.1675 | -0.1908 | \|rho\| < 0.3 |
| `arousal vs log_n_words` | 0.1035 | 0.2859 | \|rho\| < 0.3 |
| Score global | 12/12 | 12/12 | 12/12 |

Le pont améliore nettement la validité convergente et externe sur l’arousal (+0,0748 d’AUC réactions, corrélations convergentes multipliées par 4 à 15).

### Accord avant / après

- **Valence** : Pearson `0.8233`, Spearman `0.8385`, MAE `0.0379` (moyenne `0.5177 -> 0.4957`, écart-type `0.0813 -> 0.0733`).
- **Arousal** : Pearson `0.2972`, Spearman `0.4455`, MAE `0.0408` (moyenne `0.5081 -> 0.4970`, écart-type `0.0484 -> 0.0449`). Le réordonnancement en arousal s’explique par la faiblesse du signal NRC seul sur les indices d’activation.

### Distribution par décennie (échantillon italien)

| Décennie | n | V avant | V après | A avant | A après |
|---|---|---|---|---|---|
| 2000 | 6 703 | 0.5156 | 0.4954 | 0.5108 | 0.5026 |
| 2010 | 19 455 | 0.5163 | 0.4949 | 0.5087 | 0.4946 |
| 2020 | 3 633 | 0.5296 | 0.5010 | 0.4995 | 0.4996 |

### Comparaison internationale (moyennes ajustées de `log_n_words`, avec `sample_x_test.csv`)

| Parlement | V avant (brut / ajusté) | V après (brut / ajusté) | A avant (brut / ajusté) | A après (brut / ajusté) |
|---|---|---|---|---|
| `assemblee` | 0.4815 / 0.4803 | 0.4815 / 0.4806 | 0.5265 / 0.5267 | 0.5265 / 0.5269 |
| `senat` | 0.4769 / 0.4755 | 0.4769 / 0.4758 | 0.5170 / 0.5172 | 0.5170 / 0.5175 |
| `italia` | 0.5177 / 0.5172 | 0.4957 / 0.4953 | 0.5081 / 0.5082 | 0.4970 / 0.4971 |
| `uk_commons` | 0.5056 / 0.5107 | 0.5056 / 0.5094 | 0.5004 / 0.4996 | 0.5004 / 0.4988 |
| `us_congress` | 0.5134 / 0.5169 | 0.5134 / 0.5160 | 0.4984 / 0.4978 | 0.4984 / 0.4973 |

Avant pont, l’Italie (NRC seule) présentait un biais positif en valence (`0.5172` ajusté, au-dessus du Congrès US). Après pont, elle se positionne à `0.4953` en valence (entre la France et les parlements anglophones) et `0.4971` en arousal (alignée sur le professeur anglais).

## 3. Intégration et commandes

- Option `EnsembleScorer.bridge_other: bool = False` dans `src/hparis/ensemble.py` : lorsque activée, toute ligne routée en `"other"` (dont les discours sans `source` comme `x_Italia.csv`) passe par `self.bridge.predict(...)`.
- Module `src/hparis/italy.py` : vérification des colonnes, échantillonnage par morceaux (`usecols`), comparaison avant/après et comparaison internationale.

Commande d’évaluation sur `x_Italia.csv` (sans ré-entraîner) :
```bash
PYTHONPATH=src python -m hparis.italy --model models/ensemble_v6.joblib --nrows 30000
```

Commande de ré-entraînement complet de l’ensemble v6 (à exécuter lors de l’intégration finale) :
```bash
PYTHONPATH=src python -m hparis.ensemble_fit --v6 --out models/ensemble.joblib
```

## 4. Limites

- **Traduction** : les colonnes `nrc_*`, `en_*` et `ctx_*` dépendent de la qualité de la traduction anglaise fournie pour l’italien (perte possible de nuances idiomatiques ou de ponctuation).
- **Domaine** : le pont est entraîné uniquement sur des discours parlementaires anglophones (`uk_commons`, `us_congress`), sans adaptation de domaine sur le corpus italien.
- **Absence de notes humaines italiennes** : la validité est mesurée sans vérité terrain (signaux convergents, réactions d’audience, cohérence internationale) ; aucun CCC humain n’est mesurable directement sur l’italien.
- **Corrélation à la longueur en arousal** : `A ~ log_n_words` atteint `0.2859` après pont, sous le seuil indicatif de `0.30` mais proche de la limite.
