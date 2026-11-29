# Modèle texte EmoBank + SemEval-2018 V-reg (`hparis.emobank`)

## Rôle dans le pipeline

`hparis.emobank` est le modèle texte de référence entraîné de zéro (TF-IDF mots 1-2 + caractères 3-5, régression Ridge), sans aucun modèle pré-entraîné. Il constitue la composante la plus lourde du méta-modèle en anglais (~30 % en valence, ~35 % en arousal).

## Données humaines et licences

1. **EmoBank** (Buechel & Hahn, EACL 2017) : ~10 061 phrases anglaises annotées sur une échelle continue [1, 5] en valence (V) et arousal (A), avec séparation officielle `train` (8 062) / `dev` (999) / `test` (1 000).
2. **SemEval-2018 Task 1 V-reg anglais** (Mohammad et al., 2018) : 2 567 tweets anglais annotés en valence continue dans [0, 1] (`train` 1 181, `dev` 449, `test-gold` 937).
   - **Licence** : usage recherche et éducatif non commercial (voir `data/external/semeval2018/LICENCE_NOTE.txt`).
   - **Utilisation** : ajouté uniquement à l’entraînement de la **valence** (EI-reg a été écarté pour l’arousal lors de N8). Les scores sont standardisés sur la moyenne et l’écart-type de la valence EmoBank avant concaténation, avec pondération `1,0`.

## Démarche de réglage (sur EmoBank `dev` uniquement)

Le protocole respecte strictement l’isolement du jeu `test` et du benchmark hors domaine **ParlaSent EN** (5 200 phrases parlementaires à 3 niveaux, 2 600 à 6 niveaux) :
1. **Ajout de SemEval-2018 V-reg** (poids testés : `0,25`, `0,50`, `1,00`) : amélioration monotone sur EmoBank `dev`, EmoBank `test` et ParlaSent (3 et 6 niveaux). Le poids `1,00` est retenu.
2. **Réglage par axe sur EmoBank `dev`** (`alpha`, `sublinear_tf`, `min_df`, `max_features`, poids relatifs mots/caractères) :
   - **Valence** : `sublinear_tf=True`, `min_df=(1, 2)` (mots=1, caractères=2), poids `(1,0, 1,0)`, `alpha=2,0`.
   - **Arousal** : `sublinear_tf=False`, `min_df=(1, 2)`, poids `(1,0, 1,0)`, `alpha=5,0`.
   - `max_features` limité et la pondération asymétrique mots/caractères n’ont pas amélioré `dev`.

## Résultats avant / après (corrélation de Spearman)

| Configuration | EmoBank dev V | EmoBank dev A | EmoBank test V | EmoBank test A | ParlaSent 3 niv. | ParlaSent 6 niv. |
|---|---|---|---|---|---|---|
| Avant (EmoBank seul, `alpha=3.0`, `min_df=(2,3)`) | 0,5227 | 0,3853 | 0,5527 | 0,3129 | 0,4233 | 0,4845 |
| Après (per-axe + SemEval V-reg poids 1,0) | **0,5402** | **0,3938** | **0,5748** | **0,3162** | **0,4449** | **0,5124** |
| Gain | +0,0175 | +0,0085 | +0,0221 | +0,0033 | +0,0216 | +0,0279 |

Taille du modèle sauvegardé (`models/emobank_tfidf.joblib`) : ~7,4 Mo ; inférence sur 10 000 phrases : ~4,7 s.

## Reproduction

```bash
python -m hparis.emobank train
python -m hparis.emobank score --name sample_x_test
```
