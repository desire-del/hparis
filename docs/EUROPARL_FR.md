# Projection cross-lingue Europarl v7 pour le français (N13)

## Démarche

1. **Corpus parallèle officiel** : échantillon de 60 000 paires de phrases alignées français-anglais issues d'Europarl v7 (`https://www.statmt.org/europarl/v7/fr-en.tgz`), filtrées sur une longueur de 5 à 60 mots de chaque côté (pas d'étiquette humaine, traductions parlementaires humaines officielles).
2. **Notation anglaise au niveau phrase** : le côté anglais est noté par les composantes texte de `models/ensemble_v6.joblib` ne nécessitant aucune colonne du concours (`emobank`, `warriner`, `vader`, `lex_peak`, `transfer_sent` mappé sur `transfer`, et `intensity` ; `arousal_lex` est pris en charge s'il est présent). Les composantes sont standardisées via `ensemble.stats`, combinées par le `MetaStack` anglais (`nrc` et `nrc_peak` absents restent à 0,0), puis replacées sur `[0, 1]` via `output_scale`.
3. **Projection et entraînement de zéro** : la note anglaise est reportée comme étiquette argent sur la phrase française alignée. Un modèle texte français (`EuroparlFrScorer` dans `src/hparis/europarl.py`) est entraîné de zéro avec `TfidfVectorizer` (mots 1-2 et caractères `char_wb` 3-5, `max_features=80000`, `min_df=5`) + `Ridge`, avec sélection d'hyperparamètre `alpha` en validation croisée groupée (`GroupKFold` à 5 plis par blocs de 1 000 lignes du corpus source).
4. **Inférence sur discours** : à l'inférence (`predict`), les discours français sont découpés en tronçons de ~50 mots terminés en fin de phrase et pondérés par le nombre de mots (`chunked_model`), puis bornés à `[0, 1]`.

## Résultats mesurés

- **Fidélité hors pli (CV groupée sur 60 000 paires, `alpha=3.0`)** :
  - Valence : Pearson = **0,8500**, Spearman = **0,8424**
  - Arousal : Pearson = **0,7721**, Spearman = **0,7633**
- **Accord avec le pont français v6 (`sample_x_test.csv`, 4 941 discours FR)** :
  - Valence : Pearson = **0,7234**, Spearman = **0,6889**
  - Arousal : Pearson = **0,6699**, Spearman = **0,5820**
- **Validité FR (`validity.run_checks`)** :
  - `EuroparlFrScorer` seul : **11/12** tests réussis (8/8 tests convergents, 3/3 tests discriminants avec `|rho| < 0,3` sur la longueur), mais `external_reaction` AUC FR = **0,3957** (< 0,5).
  - Pont français v6 seul : **12/12** tests réussis.
- **Temps d'inférence** : **2,53 s** sur 4 941 discours FR (**5,1 s / 10 000 lignes**).

## Décision

Le modèle est conservé comme **composante française optionnelle** (`EuroparlFrScorer`, `models/europarl_fr.joblib`, `src/hparis/europarl.py`), sans remplacer le pont français v6 dans `EnsembleScorer` tant que son AUC de réaction externe FR reste inférieure à 0,5.

## Licence et source

- Corpus : Europarl Parallel Corpus v7 (`fr-en.tgz`), Philipp Koehn (2005), *Europarl: A Parallel Corpus for Statistical Machine Translation*, MT Summit X.
- Origine : débats publics du Parlement européen (1996-2011), redistribués librement sur `statmt.org` sans restriction de droit d'auteur pour la recherche (voir `data/external/europarl/LICENCE_NOTE.txt`). Les données brutes téléchargées sont ignorées par git.

## Limites

- **Étiquettes argent** : le modèle apprend une approximation du professeur anglais v6 (et hérite notamment des limites de `intensity` sur l'arousal), pas des annotations humaines françaises directes.
- **Écart de domaine (européen vs national)** : le registre feutré et traduit du Parlement européen diffère des débats nationaux (Assemblée nationale, Sénat) et des réactions d'hémicycle (applaudissements, interruptions), ce qui explique la corrélation négative avec la longueur (`-0,2247`) et la baisse d'AUC de réaction FR.
