# Modèle texte v7 sans pré-entraînement : plongements PPMI+SVD + têtes supervisées (`hparis.emobank_neural`)

## Objectif et contraintes

Améliorer la prédiction de valence (V) et d’arousal (A) sur phrases anglaises sans aucun modèle pré-entraîné ni vecteur externe téléchargé, en apprenant d’abord des plongements de mots de zéro sur notre propre corpus parlementaire anglais puis en comparant cinq têtes supervisées sur EmoBank et ParlaSent EN.

## Méthode

1. **Plongements de mots appris de zéro (`WordEmbeddings.fit_ppmi_svd`)** :
   - `gensim` n’étant pas installé dans l’environnement, les vecteurs sont appris par factorisation d’une matrice PPMI (Positive Pointwise Mutual Information) de cooccurrences avec `TruncatedSVD` de `scikit-learn` en **300 dimensions**.
   - **Corpus d’apprentissage** : 200 000 discours anglais tirés de `data/raw/x_train_final.csv` (`uk_commons` et `us_congress`, 100 000 par source, lus par morceaux de 50 000 lignes avec `usecols`), complétés par les phrases d’EmoBank `train` et `dev` (209 061 documents au total).
   - **Paramètres** : vocabulaire maximal de 35 000 mots (`min_count=5`), fenêtre symétrique de 5 mots pondérée par `1/d`, lissage de distribution de contexte `alpha=0,75` (Levy, Goldberg & Dagan, 2015), pondération `U * sqrt(Sigma)` puis normalisation L2 par mot (`9 598 872` entrées non nulles dans la matrice PPMI, appris en `83,3 s`).

2. **Encodage de phrases (`SIFVectorizer`)** :
   - Moyenne pondérée SIF (`a / (a + p(w))`) des vecteurs de mots, retrait de la première composante principale (PC1) apprise sur `train`, puis normalisation L2.

3. **Cinq têtes supervisées comparées (réglage strict sur EmoBank `dev`, critère Spearman)** :
   - **(a) `a_tfidf_ridge`** : référence TF-IDF mots (1-2) + caractères (3-5) + Ridge (`hparis.emobank`).
   - **(b) `b_sif_ridge`** : moyenne SIF + Ridge (réglage `sif_a` et `alpha` sur `dev` : V `0,001 / 10,0`, A `0,003 / 3,0`).
   - **(c) `c_concat_ridge`** : concaténation TF-IDF (mots + caractères) + SIF pondéré + Ridge (V `w_sif=0,5, alpha=5,0`, A `w_sif=1,0, alpha=5,0`).
   - **(d) `d_sif_mlp`** : `StandardScaler` + `MLPRegressor` sur SIF (V `(256, 64), alpha=5,0`, A `(256, 64), alpha=5,0`).
   - **(e) `e_blend_concat_mlp`** : mélange convexe de (c) et (d) réglé sur `dev` (`0,85 * concat + 0,15 * mlp` en V et en A).

## Résultats sur EmoBank `test` et ParlaSent EN (hors domaine)

| Modèle | EmoBank test V (Pearson) | EmoBank test V (Spearman) | EmoBank test A (Pearson) | EmoBank test A (Spearman) | ParlaSent 3 niv. (Pearson / Spearman) | ParlaSent 6 niv. (Pearson / Spearman) |
|---|---|---|---|---|---|---|
| (a) TF-IDF + Ridge | 0,5569 | 0,5631 | 0,3600 | 0,3162 | 0,4308 / 0,4279 | 0,4904 / 0,4925 |
| (b) SIF + Ridge | 0,5232 | 0,5403 | 0,2958 | 0,2671 | 0,5069 / 0,5132 | 0,5879 / 0,5975 |
| (c) Concat TF-IDF + SIF + Ridge | **0,5918** | 0,6006 | **0,3709** | **0,3212** | 0,5268 / 0,5317 | 0,6046 / 0,6145 |
| (d) SIF + MLPRegressor | 0,5043 | 0,5127 | 0,2731 | 0,2419 | 0,4578 / 0,4627 | 0,5403 / 0,5461 |
| (e) Mélange (c) + (d) (`0,85 / 0,15`) | 0,5917 | **0,6009** | 0,3686 | 0,3185 | **0,5284 / 0,5339** | **0,6069 / 0,6170** |

## Choix retenu et livraison

- **Modèle retenu** : `e_blend_concat_mlp` (`0,85 * c_concat_ridge + 0,15 * d_sif_mlp`), réentraîné sur EmoBank `train + dev` (avec SemEval-2018 V-reg pondéré à `1,0` pour la valence).
- **Gains principaux par rapport à la référence (a)** :
  - EmoBank `test` valence : `+0,0348` en Pearson (`0,5569 -> 0,5917`), `+0,0378` en Spearman (`0,5631 -> 0,6009`).
  - ParlaSent EN hors domaine (discours parlementaires) : `+0,1061` en Spearman à 3 niveaux (`0,4279 -> 0,5339`) et **`+0,1245` en Spearman à 6 niveaux** (`0,4925 -> 0,6170`).
  - EmoBank `test` arousal : gain modéré (`0,3600 -> 0,3686` en Pearson pour le mélange, `0,3709` pour `c_concat_ridge`).
- **Classe et autonomie** : `DualAxisNeuralModel` (`predict(texts) -> (n, 2)` sur `[0, 1]`), compatible avec `DualAxisTextModel`, sauvegardé dans `models/emobank_neural.joblib` avec les plongements inclus (aucune dépendance à `data/external` à l’inférence).
- **Temps d’inférence (10 000 discours découpés en phrases, `sample_x_test`)** : **17,89 s** (sous la limite de 60 s), 0 NaN, sorties dans `[0,3683, 0,6079]`.

## Limites

1. **Arousal** : les plongements distributionnels appris sur les cooccurrences parlementaires améliorent fortement la généralisation en valence sur ParlaSent, mais apportent peu sur l’arousal d’EmoBank (dimension davantage portée par l’intensité lexicale et la ponctuation que par le contexte thématique).
2. **MLP seul** : avec ~8 000 phrases d’entraînement, `MLPRegressor` seul sur 300 dimensions (`d_sif_mlp`) sur-ajuste légèrement et atteint `max_iter=200` sans converger complètement ; il reste néanmoins utile à faible poids (`0,15`) dans le mélange.
3. **Empreinte mémoire** : l’inclusion de la table de 35 000 vecteurs (300 dim) rend `models/emobank_neural.joblib` plus volumineux qu’un simple TF-IDF.

## Reproduction

```bash
python -m hparis.emobank_neural train
python -m hparis.emobank_neural benchmark --nrows 10000
```
