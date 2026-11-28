# Rapport : ce que l'audit des données nous apprend

*28/11 · à partir de [DATA_AUDIT.md](DATA_AUDIT.md) et du notebook
[ds_data_audit.ipynb](../notebooks/01_eda/ds_data_audit.ipynb). Les **hypothèses** sont signalées comme telles.*

> Les conséquences sur les données (dates, langue, valeurs par défaut 0,5, colonnes autorisées, doublons) sont appliquées
> par `make preprocess` : voir [PREPROCESSING.md](PREPROCESSING.md).

## En bref

1. **Il n'y a pas de cibles d'entraînement.** On estime valence et arousal sans étiquettes, et seul le leaderboard
   compare nos estimations aux vraies cibles.
2. **Le split officiel est groupé par texte.** Il faut valider avec `make_folds` : un `KFold` classique fait fuiter
   21 % des lignes de validation.
3. **Train et test se ressemblent** (une fois les doublons retirés). Une validation sur le train sera représentative du test.
4. **Les interventions françaises sont courtes**, donc leurs scores lexicaux sont bruités. C'est le principal biais
   à corriger, puis à documenter.
5. **Italia est un autre domaine** : on peut l'utiliser pour comparer, jamais pour extrapoler sans le dire.

## Interprétations et conséquences

| # | Constat | Interprétation | Conséquence |
|---|---|---|---|
| 1 | Pas de `y_train` ; `y_test_zero` ne contient que des zéros | Le problème n'est pas une régression supervisée mais l'**estimation d'une variable latente** (le ton réel de chaque intervention) | Méthodes sans étiquettes (moyenne NRC, shrinkage). Évaluation par le leaderboard, une annotation humaine et des tests de validité. **Ne pas sonder le leaderboard** pour deviner les cibles (Art. 7 bis v) |
| 2 | 0 % de textes du test dans le train, alors que 21,5 % des lignes du train sont des doublons | Les organisateurs ont **groupé le split par texte exact** | Toujours valider avec `make_folds` (fuite de 21,0 % avec `KFold`, 0 % avec `make_folds`) |
| 3 | 10,2 % des lignes sont des formules répétées ≥ 100 fois (« Quel est l'avis du Gouvernement ? ») | Leur score lexical repose sur très peu de mots (médiane 4 mots NRC contre 30 ailleurs ; 5 % sans aucun mot reconnu contre 0,3 %). Il est donc surtout du bruit, alors qu'elles pèsent 10 % des lignes | Un même texte doit recevoir la même prédiction ; regarder les scores **avec et sans** ces formules |
| 4 | 0,12 % des groupes de copies n'ont pas les mêmes features | **Hypothèse** : traduction ou recalcul différent selon la copie | À investiguer, effet probablement négligeable |
| 5 | 7,4 % des lignes du test ont un quasi-doublon dans le train (casse ou ponctuation près) | Le split n'est groupé que sur le texte **exact** | Sans cibles, pas de « cible moyenne du texte » possible (piste n° 4 de PROBLEM.md caduque). Garder seulement la cohérence des prédictions entre quasi-doublons |
| 6 | AUC adversariale 0,505 (textes distincts), KS max 0,051, mêmes années en train et en test | Le split est aléatoire, stratifié par parlement et par année, sans dérive | La validation sur le train est représentative ; pas besoin de validation chronologique |
| 7 | Fichier train trié par parlement puis par date | Les N premières lignes viennent toutes de l'Assemblée | Toujours tirer au hasard (`load_train(sample=N)`) |
| 8 | `sample_x_test` est un sous-ensemble du **train** | Piège de nommage | Ne pas l'utiliser comme aperçu du test |
| 9 | Médiane de 15 mots (Assemblée) et 11 (Sénat) contre 69 (Communes) et 38 (Congrès) ; ≤ 5 mots NRC reconnus pour 41 % (Assemblée) et 47 % (Sénat) des interventions | Une moyenne sur peu de mots est très bruitée : pour 5 mots, erreur ≈ 0,06, plus que l'écart réel entre discours (≈ 0,05) | **Shrinkage** vers la moyenne du parlement ; scores et limites toujours rapportés **par parlement** |
| 10 | Familles B, D, G, H calculées sur une **traduction anglaise** non fournie | Pour le FR, ces scores mesurent la traduction automatique, pas le texte d'origine | Biais FR ≠ EN à écrire dans le dossier de méthodologie |
| 11 | `nrc_*_mean` vaut 0,5 quand aucun mot n'est reconnu (0,8 % des lignes, 1,7 % au Sénat) | Ce 0,5 est une valeur par défaut, pas une mesure neutre | Ajouter un indicateur « aucun mot reconnu », ne pas lire 0,5 comme « neutre » |
| 12 | Features propres (0 NaN, bornes respectées), mais 1 colonne en double et 10 paires très corrélées | Mêmes mesures en plusieurs versions : longueurs (famille A), versions FR et EN d'un même indicateur (F et G), nombre de mots NRC (B) | Retirer `ctx_high_arousal_fraction` (copie exacte de `nrc_A_fraction_above_060`) |
| 13 | Rires, applaudissements et interruptions : > 99,5 % de zéros. Applaudissements à 96 % à l'Assemblée (19 lignes au Sénat) ; crochets à 89 % au Congrès | **Hypothèse** : les annotations de séance ont été retirées au nettoyage, et ce qui reste dépend des conventions de transcription de chaque parlement | Ne pas comparer la « théâtralité » entre parlements. Un test de validité fondé sur ces réactions ne vaut que pour l'Assemblée. Retirer `native_square_bracket_density`, qui identifie la source plutôt que le ton |
| 14 | 128 colonnes documentées (familles E, I : TF-IDF + SVD) non fournies | Calculées sur la traduction anglaise, absente | Les recréer sur le texte d'origine, entraînées de zéro (autorisé) |
| 15 | Italia : AUC adversariale 1,00, KS max 0,56, sans `id` ni `source` | Autre langue, autre style | Usage comparatif seulement (tâche 2), avec la limite affichée |
| 16 | Périodes différentes selon le parlement (UK s'arrête en 2019, l'Assemblée commence en 2007) | Une tendance globale mélangerait des parlements différents selon l'année | Toute analyse temporelle doit être faite **par parlement** |
| 17 | Les textes contiennent des noms (« La parole est à M. … ») | Données personnelles (Art. 7 bis) | Ne jamais afficher de texte nominatif ; aucune conclusion sur une personne nommée |

## Priorités par rôle

| Rôle | Action |
|---|---|
| P1 | Poser les questions ci-dessous aux organisateurs ; imposer `make_folds` partout |
| P3 | Indicateurs « aucun mot NRC reconnu » ; recréer E/I sur le texte d'origine ; retirer les colonnes redondantes |
| P4 / P5 | Méthodes sans étiquettes (moyenne NRC, shrinkage, modèles texte entraînés de zéro), comparées par parlement |
| P6 | Dossier de méthodologie : biais de traduction, textes courts, formules procédurales, Italia hors domaine, réactions du public non comparables |

## Questions ouvertes pour les organisateurs

1. Confirmez-vous qu'aucune cible d'entraînement ne sera fournie ?
2. Quelle est la métrique, et quelle est l'échelle des cibles ? Si c'est un RMSE, la calibration compte autant que le classement.
3. Comment les chunks sont-ils notés et pondérés ?
4. Un corpus externe annoté (EmoBank) est-il autorisé ?
5. Quelle est l'heure limite des livrables : 16:00 ou 18:00 ?
