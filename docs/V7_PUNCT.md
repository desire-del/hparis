# Modèle texte sensible à la ponctuation (`hparis.emobank`, `hparis.v7_mimic`)

## Principe

Le TF-IDF mots par défaut ignore la ponctuation et met tout en minuscules. Or, sur des phrases courtes, la ponctuation expressive (`!`, `?`, `...`, `!!`) et les mots en majuscules sont un signal direct d’arousal.

L’option `punctuation=True` (`--punctuation` en CLI) ajoute dans `hparis.emobank` :

1. **Tokenisation mots (`punct_tokenize`)** : conserve les jetons `!`, `?`, `...`, `!!` et ajoute un jeton `__ALLCAPS__` après tout mot d’au moins 2 lettres entièrement en majuscules (les n-grammes de caractères 3-5 restent inchangés).
2. **5 traits explicites standardisés (`PunctuationFeatures` + `StandardScaler`)** : nombre de `!`, nombre de `?`, nombre d’ellipses, part de mots en majuscules, présence de ponctuation répétée (`[!?]{2,}`), concaténés dans le `FeatureUnion`.

## Évaluation sur données humaines (EmoBank seul, sans SemEval)

Alpha réglé sur EmoBank `dev` uniquement :
- Base (`punctuation=False`) : V `alpha=2.0`, A `alpha=5.0`.
- Ponctuation (`punctuation=True`) : V `alpha=3.0`, A `alpha=10.0`.

| Configuration | EmoBank dev V (Spearman) | EmoBank dev A (Spearman) | EmoBank test V (Spearman / Pearson) | EmoBank test A (Spearman / Pearson) | ParlaSent 3 niv. | ParlaSent 6 niv. |
|---|---|---|---|---|---|---|
| Base (`punctuation=False`) | 0,5293 | 0,3938 | 0,5631 / 0,5569 | 0,3162 / 0,3600 | 0,4290 | 0,4927 |
| Ponctuation (`punctuation=True`) | 0,5293 | 0,3907 | **0,5666 / 0,5581** | **0,3363 / 0,4506** | **0,4333** | **0,4952** |
| Écart | 0,0000 | -0,0031 | +0,0035 / +0,0012 | **+0,0201 / +0,0906** | +0,0043 | +0,0025 |

Le gain en arousal sur EmoBank `test` dépasse +0,01 (+0,0201 en Spearman, +0,0906 en Pearson) sans perte en valence ni hors domaine sur ParlaSent.

## Modèle `v7_mimic` et prédictions `s5_punct.csv`

- Modèle reconstruit avec `--glove --extra --punctuation` (10 000 discours anglais par parlement, 20 000 au total) : `models/v7_mimic_punct.joblib` (fidélité pont OOF Pearson V 0,8269 / A 0,7824 ; calibration 10 000 lignes gain V 4,0896 / A 2,7569).
- Prédictions par blocs de 2 000 lignes sur `data/raw/x_test_final.csv` (372 812 lignes) : `submissions/s5_punct.csv` (colonnes et ordre des `id` identiques à `data/raw/y_test_zero.csv`, aucune valeur manquante, valeurs dans `[0, 1]`).
- Corrélation avec `models/v7_mimic.joblib` sur les 372 812 lignes :
  - Valence : Pearson 0,9721, Spearman 0,9614
  - Arousal : Pearson 0,7072, Spearman 0,8994

## Reproduction

```bash
python -m hparis.emobank train --no-semeval --punctuation
python -m hparis.v7_mimic fit --per-source 10000 --glove --extra --punctuation --out models/v7_mimic_punct.joblib
python -m hparis.v7_mimic submit --model models/v7_mimic_punct.joblib --chunksize 2000 --out submissions/s5_punct.csv
```
