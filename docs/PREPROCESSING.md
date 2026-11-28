# Prétraitement

*28/11 · code : [src/hparis/preprocess.py](../src/hparis/preprocess.py), [src/hparis/columns.py](../src/hparis/columns.py),
[scripts/preprocess.py](../scripts/preprocess.py). Chaque étape applique une conséquence du
[rapport d'audit](RAPPORT_AUDIT.md).*

## Principe

Il n'y a pas de cibles d'entraînement : on ne peut donc pas vérifier qu'une correction « améliore » les résultats.
Le prétraitement ne fait que des corrections **sûres** :

- **aucune ligne supprimée**, **aucune valeur fournie modifiée** ;
- des colonnes sont **ajoutées** pour signaler les pièges trouvés par l'audit ;
- tout le monde part des **mêmes fichiers**, au lieu de corriger chacun à sa façon.

## Utilisation

```bash
make parquet       # une fois : CSV -> parquet
make preprocess    # une fois : environ 40 s, pic de 7,4 Go de RAM
```

Le script écrit trois fichiers dans `data/processed/` (ignorés par git) :
`x_train_final_prep.parquet`, `x_test_final_prep.parquet` et `x_Italia_prep.parquet`.

```python
from hparis import config
from hparis.data import load
from hparis.columns import allowed_numeric_columns
from hparis.preprocess import mask_defaults

train = load(config.TRAIN_PREP)           # TEST_PREP, ITALIA_PREP
inputs = allowed_numeric_columns(train)   # colonnes autorisées comme entrées d'un modèle
train_nan = mask_defaults(train)          # les 0,5 par défaut deviennent NaN
```

## Étape 1 : dates et langue

**Problème (audit).** 3 dates du train et 3 du test sont invalides (mois `00`, ex. `2015-00-26`). Une lecture
classique les transforme en date vide ou fausse. Italia a en plus 226 dates vides. Rien n'indique la langue, alors
que le français et l'anglais se comportent très différemment (longueur des textes, traduction).

**Ce qui est fait.**

| Colonne | Contenu |
|---|---|
| `year` | Année lue dans les 4 premiers caractères : disponible même quand le mois est faux (vide seulement pour les 226 dates vides d'Italia) |
| `date_parsed`, `date_valid` | Date lue strictement au format AAAA-MM-JJ ; `NaT` et `date_valid = False` si elle est invalide |
| `lang` | `fr` (Assemblée, Sénat), `en` (Communes, Congrès), `it` (Italia) |
| `source` | `"italia"` pour le fichier italien, qui n'avait pas cette colonne |

**Pourquoi.** On garde l'information fiable (l'année) sans inventer de mois. La langue permet de séparer ou de comparer
FR et EN en une ligne de code.

## Étape 2 : les valeurs par défaut 0,5

**Problème (audit).** Quand le lexique NRC ne trouve aucun mot qui convient, les organisateurs stockent **0,5**,
le « neutre » de leur échelle. Le dictionnaire des features l'écrit : *« valeur 0,5 si aucun mot reconnu »*.
Dans les données, les 6 597 lignes du train sans aucun mot reconnu ont toutes `nrc_V_mean = 0,5`, tandis que
5 475 autres lignes ont une **vraie** moyenne de 0,5. Dans la colonne, les deux cas sont indiscernables :
« neutre » et « pas de mesure » s'affichent pareil.

On ne peut pas non plus remplacer tous les 0,5 : beaucoup sont de vraies mesures (49 % des `nrc_V_median` valent 0,5).

**Ce qui est fait.** Pour chaque groupe de colonnes, une règle tirée du dictionnaire dit **quand** le 0,5 est un
défaut. Le prétraitement ajoute un indicateur 0/1 et laisse la valeur intacte.

| Indicateur | Le 0,5 est un défaut si… | Colonnes concernées | Type |
|---|---|---|---|
| `nrc_no_hit` | aucun mot NRC reconnu (`nrc_n_hits = 0`) | les 18 `nrc_{V,A,D}_{mean,min,max,median,q10,q90}` | exacte |
| `ctx_no_negative_word` | aucun mot avec V < 0,40 | `ctx_arousal_mean_negative` | exacte |
| `ctx_no_positive_word` | aucun mot avec V > 0,60 | `ctx_arousal_mean_positive` | exacte |
| `ctx_no_negation_scope` | aucun mot reconnu dans les 4 mots qui suivent une négation | `ctx_negation_scope_valence_mean`, `ctx_negation_scope_arousal_mean` | exacte |
| `ctx_no_exclamation` | pas de « ! » dans le texte d'origine | `ctx_before_exclamation_arousal_mean` | croisée |
| `ctx_no_question` | pas de « ? » dans le texte d'origine | `ctx_after_question_valence_mean` | croisée |

`nrc_n_hits` (nombre de mots reconnus) est ajouté à côté.

**Règles exactes et règles croisées.**
- **Exactes** : la condition et la valeur viennent du même texte (la traduction anglaise). La condition suffit à prouver le
  défaut. Sur train, test et Italia : **0 exception**. Le script s'arrête si une exception apparaît un jour.
- **Croisées** : la présence de « ! » ou « ? » est lue sur le **texte d'origine**, mais la valeur est calculée sur la
  **traduction anglaise**, qui ajoute parfois un « ? ». Une ligne n'est donc signalée que si la valeur vaut aussi 0,5.
  Les vraies mesures restent intactes (25 dans le train, 8 dans le test, 20 dans Italia pour « ? » ; 1 dans le train pour
  « ! »), toutes en français ou en italien.

**Résultats** (part des lignes signalées) :

| Indicateur | Train | Test | Italia |
|---|---|---|---|
| `nrc_no_hit` | 0,8 % | 0,5 % | 0,8 % |
| `ctx_no_negative_word` | 38,0 % | 36,4 % | 53,8 % |
| `ctx_no_positive_word` | 14,4 % | 10,3 % | 9,3 % |
| `ctx_no_negation_scope` | 62,8 % | 61,7 % | 71,7 % |
| `ctx_no_exclamation` | 88,1 % | 85,8 % | 94,5 % |
| `ctx_no_question` | 77,3 % | 81,5 % | 92,2 % |

**Comment s'en servir.**
- **Arbres de décision** (LightGBM) : garder les valeurs brutes, ajouter les indicateurs en entrée.
- **Modèles linéaires** : `mask_defaults(df)`, puis imputer (par exemple par la médiane du parlement), en gardant les indicateurs.
- **Scores sans étiquettes** : ne pas lire 0,5 comme « neutre » quand `nrc_no_hit = 1`. Le shrinkage d'Ayoub
  (`hparis.lexicon`) ramène déjà ces lignes vers la moyenne de leur parlement.

## Étape 3 : colonnes autorisées comme entrées

**Problème (audit et décisions d'équipe).** Certaines colonnes ne doivent pas entrer dans un modèle :
- **réactions du public** (6 colonnes : rires, applaudissements, interruptions, crochets) : elles décrivent la salle, pas
  l'orateur, et sont réservées à la validation des scores. Elles sont aussi très déséquilibrées entre parlements :
  96 % des applaudissements viennent de l'Assemblée, 89 % des crochets du Congrès ;
- **une copie exacte** : `ctx_high_arousal_fraction` est identique à `nrc_A_fraction_above_060`.

**Ce qui est fait.** `hparis.columns` (écrit par Ayoub, branche `feat/columns-groups`, avec la copie exacte en plus) :
`excluded_columns(df)` liste les colonnes interdites, et `allowed_numeric_columns(df)` donne les entrées autorisées.
Sur les fichiers prétraités, on obtient 219 colonnes, indicateurs de l'étape 2 et GloVe compris.

**GloVe (50 colonnes `glove_mean_*`) : autorisées depuis le 28/11.** Elles avaient d'abord été exclues par prudence
(27/11). Elles sont réintégrées : ce sont des colonnes calculées et fournies par les organisateurs dans le jeu de
données, et nous ne téléchargeons ni n'exécutons nous-mêmes aucun modèle pré-entraîné (Art. 7).

Les 10 paires très corrélées (|r| > 0,98) ne sont **pas** retirées : les arbres les supportent, et on pourra les retirer
plus tard pour les modèles linéaires.

## Étape 4 : doublons et formules

**Problème (audit).** 21,5 % des lignes du train ont un texte en plusieurs exemplaires. 10 % sont des formules répétées
au moins 100 fois (« Quel est l'avis du Gouvernement ? »). Leur score lexical repose sur environ 4 mots reconnus,
donc il est surtout du bruit. Enfin, 7,4 % des textes du test ont un quasi-jumeau dans le train (à la casse ou la
ponctuation près).

**Ce qui est fait.**

| Colonne | Contenu |
|---|---|
| `text_norm` | Texte en minuscules, ponctuation remplacée par des espaces (même règle que l'audit) |
| `n_copies` | Nombre de lignes de train + test ayant exactement le même texte |
| `n_copies_norm` | Idem après normalisation (quasi-jumeaux) |
| `is_formula` | 1 si le texte apparaît au moins 100 fois (`FORMULA_MIN_COPIES`) |

Les copies sont comptées sur train + test ensemble. Aucune cible n'est utilisée, et une formule reste une formule quel que
soit le fichier. Italia est compté à part.

| | Train | Test | Italia |
|---|---|---|---|
| Lignes dont le texte a d'autres copies (exact) | 21,5 % | 19,6 % | 34,3 % |
| Idem après normalisation | 21,8 % | 19,9 % | 35,1 % |
| `is_formula` | 10,2 % | 7,7 % | 14,0 % |

**Comment s'en servir.**
- Un même texte doit recevoir le même score : `n_copies` et `text_norm` permettent de le vérifier.
- Rapporter les résultats **avec et sans** `is_formula`, pour que les formules ne faussent pas les moyennes.
- La validation croisée reste groupée sur le texte **exact** (`hparis.cv.make_folds`), comme le split officiel.

## Étape 5 : contrôles automatiques

Le script s'arrête en erreur si :
- le nombre de lignes ou l'ordre des ids du train change ;
- les ids du test ne sont plus exactement ceux de `y_test_zero.csv`, dans le même ordre. Sinon, toute soumission serait
  fausse sans qu'on le voie ;
- une colonne fournie gagne une valeur manquante ;
- une règle exacte de l'étape 2 a une exception, ou un indicateur signale une valeur différente de 0,5.

Il n'affiche que des agrégats, jamais de texte d'intervention (règlement, Art. 7 bis et 13).

## Ce que le prétraitement ne fait pas

| Non fait | Pourquoi |
|---|---|
| Calculer des scores (moyenne NRC, shrinkage) | C'est de la modélisation : `hparis.lexicon` (Ayoub) |
| TF-IDF sur le texte | Rôle de P5 ; on pourra recréer les familles E et I documentées mais non fournies |
| Retirer les colonnes très corrélées | Pas indispensable, et les arbres les supportent |
| Corriger les 0,12 % de groupes de copies aux features différentes | Cause inconnue, effet négligeable |
| Adapter `train.py` / `predict.py` | Ils supposent l'existence de `y_train`, absent |

## Limites

- Le seuil `is_formula` (100 copies) est un choix pratique, pas une valeur démontrée.
- `n_copies` dépend des fichiers présents : il faut relancer `make preprocess` si les organisateurs fournissent d'autres données.
- Les règles de l'étape 2 reposent sur le dictionnaire des organisateurs ; le script vérifie qu'elles tiennent sur les données.

## Modifier le prétraitement

- **Ajouter une règle de valeur par défaut** : une entrée dans `DEFAULT_RULES` (condition, colonnes, exacte ou non).
  Le script la vérifie automatiquement sur toutes les lignes.
- **Ajouter une étape** : une fonction `df -> df` dans `preprocess.py`, appelée dans `scripts/preprocess.py`, et un test sur
  des données inventées dans `tests/test_preprocess.py` (jamais sur les vraies données).
