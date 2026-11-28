# Audit des données

Audit du paquet officiel « Hi!ckathon-Challenge » (2 archives) fait le 27/11. Tous les chiffres se reproduisent avec :

```bash
make parquet                                                # une fois
PYTHONPATH=src python scripts/audit_data.py --adversarial
```

Le script n'affiche que des agrégats, jamais de texte d'intervention (règlement, Art. 7 bis et 13).
Version interactive avec graphiques : [notebooks/01_eda/ds_data_audit.ipynb](../notebooks/01_eda/ds_data_audit.ipynb)
(tableau des contrôles automatiques en [section 7](#7-contrôles-automatiques-notebook)).
Formalisation du problème : [PROBLEM.md](PROBLEM.md).

## Résumé

| # | Constat | Gravité | Action |
|---|---|---|---|
| 1 | **Pas de cibles d'entraînement** dans le paquet officiel (seulement `y_test_zero.csv`, rempli de zéros) | 🔴 bloquant | réclamer `y_train` aux organisateurs (HFactory / Discord) |
| 2 | Le split train/test est **groupé par texte exact** : aucun texte du test n'est dans le train, alors que 21,5 % des lignes train sont des doublons | 🔴 CV faussée sinon | folds groupés par texte : `hparis.cv.make_folds` (fait) |
| 3 | `x_train_final.csv` est **trié par parlement puis par date** : les 100 000 premières lignes viennent toutes de l'Assemblée (2007-2018) | 🟠 baseline biaisée | `--sample` tire désormais au hasard (fait) |
| 4 | `sample_x_test` est un échantillon du **train**, pas du test | 🟡 piège | ne pas l'utiliser comme proxy du test |
| 5 | Une fois les doublons retirés, train et test ont la **même distribution** (AUC adversariale 0,505) | 🟢 | la CV groupée sera représentative du leaderboard |
| 6 | Les 214 features sont **propres** (aucun NaN ni inf, bornes respectées). 128 colonnes documentées (familles E, I) ne sont pas fournies | 🟢 / 🟡 | recréer E/I nous-mêmes (TF-IDF + SVD) |
| 7 | 4 familles (B, D, G, H) ont été calculées sur une **traduction anglaise** qui n'est pas fournie | 🟡 biais | à discuter dans les limites (FR traduit ≠ EN natif) |
| 8 | `x_Italia` : **autre domaine** (AUC adversariale 1,00), sans cible ni id | 🟡 | usage comparatif (tâche 2) uniquement, avec prudence |
| 9 | Règlement et présentation divergent sur les livrables et l'heure limite (18:00 ou **16:00**) | 🟠 | retenir 16:00 et faire confirmer |

## 1. Inventaire

| Fichier | Lignes × colonnes | Taille CSV | Contenu |
|---|---|---|---|
| `x_train_final.csv` | 869 896 × 218 | 1,99 Go | `id`, `clean_text`, `date`, `source` + 214 features |
| `x_test_final.csv` | 372 812 × 218 | 858 Mo | mêmes colonnes |
| `y_test_zero.csv` | 372 812 × 3 | 4 Mo | gabarit de soumission (`id` + 2 cibles à 0) |
| `x_Italia.csv` | 438 394 × 216 | 953 Mo | parlement italien : pas d'`id` ni de `source` |
| `sample_x_test.csv` / `.xlsx` | 10 000 × 218 | 23 / 17 Mo | identiques entre eux ; **sous-ensemble du train** |
| `Features_dictionary_EN_FR.xlsx` | 342 lignes × 2 langues | — | définition de chaque feature (calcul, ressource, unité) |
| `dictionnaire_thematiques_parlement.xlsx` | 10 onglets × 50 termes | — | thèmes politiques, termes FR/EN/IT, mot ou expression, polysémie |

En Parquet (`data/processed/`), l'ensemble tient en 1,1 Go et se charge en quelques secondes.

## 2. Clés, parlements et dates

- **ids** : uniques et contigus, train `0 → 869 895`, test `869 896 → 1 242 707`, aucun recouvrement.
  Les ids du test sont exactement ceux du gabarit, dans le même ordre.
- **Parlements** : exactement **25 % chacun** dans le train (217 474) et dans le test (93 203). Le split est stratifié par parlement.
- **Années** : les distributions train et test coïncident à 0,001 point près. Le split est donc **aléatoire et non temporel** :
  pas besoin de validation chronologique pour le leaderboard.
- **Couverture temporelle** : elle diffère selon le parlement, ce qui compte pour toute analyse dans le temps (tâche 2) :

  | Parlement | Début | Fin | Remarque |
  |---|---|---|---|
  | Assemblée | 2007-06 | 2024-06 | rien avant 2007 |
  | Sénat | 1996-06 | 2026-06 | |
  | UK Commons | 1988-11 | 2019-12 | **rien après 2019** |
  | US Congress | 1994-01 | 2024-12 | |
  | Italia | 2006-04 | 2022-09 | 226 dates vides |

- **Anomalies** : 3 dates invalides dans le train et 3 dans le test (mois `00`, ex. `2015-00-26`).

## 3. Textes

| | Train | Test | Italia |
|---|---|---|---|
| Médiane (mots) | 34 | 36 | 17 |
| Max (caractères) | 2 725 | 2 757 | 5 845 |
| < 5 mots | 6,6 % | 8,8 % | 17,5 % |
| Lignes dont le texte est dupliqué | 21,5 % | 19,6 % | 34,3 % |

- **Très courts côté français** : médiane de 15 mots (Assemblée) et 11 (Sénat), contre 69 (Communes) et 38 (Congrès).
  11 % des interventions FR font moins de 5 mots (« Favorable. », « Très bien ! »).
- **Plafond de longueur** : environ 2 700 caractères (440 mots) ; seuls 2 % des textes ne finissent pas par une ponctuation.
  Les interventions semblent pré-découpées ou plafonnées.
- **Formules répétées** : 701 325 textes distincts pour 869 896 lignes. 10 % des lignes sont des formules répétées ≥ 100 fois,
  surtout procédurales (« Quel est l'avis du Gouvernement ? » 21 190 fois, « Quel est l'avis de la commission ? » 16 819 fois).
- **Split groupé par texte** : 0 % des lignes test ont un texte identique dans le train. Avec un split aléatoire par ligne,
  ce serait environ 20 %. Le split a donc été fait **par texte exact**. En normalisant (casse, ponctuation), 7,4 % des
  lignes test retrouvent un quasi-doublon dans le train (« Très bien ! » contre « Très bien. »).
- `log_n_characters` correspond exactement à `len(clean_text)` : les features de style ont bien été calculées sur ce texte.
- Les textes contiennent des noms de personnes (ex. « La parole est à M. … »). Règle d'équipe : aucune conclusion nominative.

## 4. Features fournies

| Famille | Préfixe | Nb | Calculée sur | Contenu | Part de zéros |
|---|---|---|---|---|---|
| A | `log_n_*`, ponctuation… | 29 | texte d'origine | longueur, style, ponctuation | 44 % |
| B | `nrc_*` | 32 | **traduction EN** + lexique NRC VAD | valence/arousal/dominance lexicales (stats sur les mots reconnus) | 5 % |
| D | `glove_mean_*` | 50 | **traduction EN** + GloVe 50d | embedding moyen (fourni : utilisable) | 0 % |
| F | `native_*` | 37 | texte d'origine | rhétorique : pronoms, négation, applaudissements, questions… | 73 % |
| G | `en_*` | 38 | **traduction EN** | rhétorique : pronoms, modalité, connecteurs… | 78 % |
| H | `ctx_*` | 28 | **traduction EN** + NRC | émotion en contexte : portée des négations, alternances… | 29 % |
| E, I | `tfidf_svd_*`, `char_tfidf_svd_*` | 128 | traduction EN | TF-IDF + SVD (recette exacte dans le dictionnaire) | **non fournies** |

- **Qualité** : 0 NaN, 0 inf, aucune colonne constante. Toutes les valeurs respectent les bornes déclarées ([0,1], [0,0.5], binaire).
- **Redondances** : `nrc_A_fraction_above_060` est **identique** à `ctx_high_arousal_fraction`. 10 paires ont |r| > 0,98
  (`log_n_tokens` / `log_n_words` / `log_n_characters`, versions `native_*` et `en_*` des fractions de questions et d'exclamations).
- **Valeurs par défaut** : quand aucun mot n'est reconnu (0,8 % des lignes, 1,7 % au Sénat), `nrc_*_mean` vaut 0,5.
  `ctx_negation_scope_valence_mean` vaut 0,5 par défaut dans 65,8 % des lignes. Un modèle linéaire lira ces 0,5 comme
  des vraies mesures neutres : ajouter des indicateurs « aucun mot reconnu ».
- **Quasi constantes** (≥ 99 % d'une seule valeur) : `interruption_cue_present`, `native_applause_cue`, `native_laughter_cue`,
  `native_interruption_cue`, `native_square_bracket_density`. C'est utile pour la piste « théâtralité », mais le signal est rare.

## 5. Dérive entre jeux (validation adversariale)

Validation adversariale : un LightGBM essaie de deviner de quel jeu vient chaque ligne, à partir des 214 features.
AUC 0,5 = les deux jeux sont indiscernables.

| Comparaison | AUC | Lecture |
|---|---|---|
| Train vs test, toutes lignes | 0,634 | les formules répétées sont toutes d'un même côté (effet du split groupé) |
| Train vs test, un exemplaire par texte | **0,505** | aucune dérive réelle |
| Train vs Italia | **1,000** | autre langue, autre domaine (longueur des mots, négations, caractères non ASCII) |

Le test de Kolmogorov-Smirnov par feature confirme : écart maximal de 0,05 entre train et test, contre 0,56 avec Italia.

## 6. Conséquences par rôle

| Rôle | À faire |
|---|---|
| P1 (lead) | obtenir `y_train` et la métrique auprès des organisateurs ; faire confirmer l'heure limite |
| P2 (EDA) | dès réception de `y_train` : distribution des cibles par parlement et par longueur ; cible identique pour les copies d'un même texte ? |
| P3 (features) | indicateurs « aucun mot NRC reconnu » ; langue ; quasi-doublons normalisés ; recréer E/I sur le texte d'origine |
| P4 (tabulaire) | baseline LightGBM avec `make_folds` ; scores par parlement |
| P5 (NLP) | TF-IDF mots et caractères **par langue** (FR / EN), entraîné de zéro |
| P6 (évaluation) | toujours comparer avec la CV groupée ; documenter les biais (traduction, textes courts, Italia) pour le document méthodologique |

## 7. Contrôles automatiques (notebook)

Synthèse produite par [notebooks/01_eda/ds_data_audit.ipynb](../notebooks/01_eda/ds_data_audit.ipynb)
le 28/11, sur les fichiers complets, avec `RUN_ADVERSARIAL = True`. Résultat : **15 ✅ / 10 ⚠️**.
Un ⚠️ signale un point à connaître, pas forcément une erreur.

| # | Contrôle | Statut | Détail |
|---|---|---|---|
| 1 | ids train uniques et contigus | ✅ | 0 → 869 895 |
| 2 | ids test uniques et contigus | ✅ | 869 896 → 1 242 707 |
| 3 | aucun id commun train / test | ✅ | |
| 4 | ids du test = ids du gabarit, même ordre | ✅ | |
| 5 | `sample_x_test` est un échantillon du test | ⚠️ | c'est un sous-ensemble du **train** : ne pas l'utiliser comme proxy du test |
| 6 | cibles d'entraînement disponibles | ⚠️ | aucun `y_train` dans le paquet officiel |
| 7 | gabarit de soumission rempli de zéros | ✅ | le fichier ne contient aucune information sur les cibles |
| 8 | split stratifié par parlement (25 % chacun) | ✅ | |
| 9 | dates toutes valides | ⚠️ | 3 invalides dans le train, 3 dans le test (ex. mois `00`) |
| 10 | même distribution des années (split non temporel) | ✅ | écart max 0,001 pt |
| 11 | toutes les features sont documentées | ✅ | |
| 12 | aucune valeur manquante ni infinie | ✅ | NaN = 0, inf = 0 |
| 13 | bornes déclarées respectées | ✅ | 129 colonnes bornées vérifiées |
| 14 | aucune colonne constante | ✅ | |
| 15 | aucune colonne quasi constante (≥ 99 % d'une valeur) | ⚠️ | `native_laughter_cue` (99,95 %), `native_interruption_cue` (99,95 %), `native_applause_cue` (99,75 %), `interruption_cue_present` (99,60 %), `native_square_bracket_density` (99,15 %) |
| 16 | aucune colonne en double | ⚠️ | `nrc_A_fraction_above_060` = `ctx_high_arousal_fraction` |
| 17 | peu de textes dupliqués dans le train | ⚠️ | 21,5 % des lignes |
| 18 | un même texte a toujours les mêmes features | ⚠️ | 0,12 % des groupes de copies ont des features différentes |
| 19 | aucun texte du test n'est dans le train (split groupé par texte) | ✅ | exact : 0,00 % |
| 20 | aucun quasi-doublon test / train | ⚠️ | 7,4 % des lignes du test après normalisation casse et ponctuation |
| 21 | `make_folds` élimine la fuite | ✅ | 0 % de fuite, contre 21,0 % avec un `KFold` classique |
| 22 | train mélangé (pas trié) | ⚠️ | 4 blocs de parlement ; les 100 000 premières lignes viennent toutes de l'Assemblée |
| 23 | pas de dérive train / test | ✅ | KS max 0,051 |
| 24 | Italia comparable au train | ⚠️ | KS max 0,56 : autre domaine, toute application est une extrapolation |
| 25 | train et test indiscernables (textes distincts) | ✅ | AUC adversariale 0,505 |

**Ce que le notebook ajoute aux sections 1 à 6**
- **Fuite chiffrée** (n° 21) : avec un `KFold` classique, 21,0 % des lignes de validation ont leur texte exact
  dans les folds d'entraînement. Avec `make_folds`, 0 %.
- **Copies incohérentes** (n° 18) : pour 0,12 % des groupes de textes dupliqués, les copies n'ont pas toutes
  les mêmes features. Cause inconnue, à investiguer (traduction différente ? recalcul ?).
- **Textes partagés entre parlements** : 2 614 des 18 169 groupes de textes dupliqués (14,4 %) apparaissent
  dans plusieurs parlements, la quasi-totalité (> 99,9 %) entre l'Assemblée et le Sénat (même langue, mêmes
  formules procédurales).
