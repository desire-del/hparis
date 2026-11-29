# Explicabilité du modèle v6 (`EnsembleScorer` + `MetaStack` + `FrenchBridge`)

Ce document présente les résultats d’explicabilité du modèle v6 sur l’échantillon de référence `data/raw/sample_x_test.csv` (10 000 discours équilibrés entre les quatre parlements : `uk_commons` 2 613, `senat` 2 498, `us_congress` 2 446, `assemblee` 2 443). Aucune donnée cible du concours n’a été utilisée pour apprendre ces poids ; toutes les figures sont générées par `python -m hparis.explain_v6`.

## 1. Architecture et poids appris du méta-modèle (`MetaStack`)

![Poids appris du méta-modèle par langue et par axe](../reports/figures/explain_meta_weights.png)

Le méta-modèle `models/meta_stack.joblib` (`simplex_ridge`, régularisation `shrink = 0,01`) apprend des poids positifs de somme égale à 1 uniquement sur des corpus annotés par des humains (EmoBank, ParlaSent).

| Langue | Axe | Poids appris (somme = 1) |
|---|---|---|
| Anglais (`en`) | Valence | `transfer` 0,328 ; `emobank` 0,294 ; `vader` 0,254 ; `warriner` 0,117 ; `nrc` 0,007 |
| Anglais (`en`) | Éveil (`arousal`) | `emobank` 0,316 ; `intensity` 0,278 ; `transfer` 0,216 ; `lex_peak` 0,090 ; `nrc_peak` 0,059 ; `warriner` 0,021 ; `nrc` 0,021 |
| Français (`fr`) | Valence | `transfer` 0,711 ; `nrc` 0,289 |
| Français (`fr`) | Éveil (`arousal`) | `transfer` 0,677 ; `nrc` 0,206 ; `nrc_peak` 0,116 |
| Autre (`other`) | Valence / Éveil | `nrc` 1,000 / `nrc` 0,500 + `nrc_peak` 0,500 |

Lecture pour le jury : en anglais, les signaux supervisés appris sur données humaines (`emobank`, `transfer`, `intensity`) dominent largement la simple moyenne lexicale (`nrc` < 0,021), tandis que `vader` reste utile sur la valence (0,254) mais est exclu de l’éveil car il suit la longueur du discours.

## 2. Contribution et ablation sur `sample_x_test` (10 000 discours)

![Contribution et ablation des composantes sur sample_x_test](../reports/figures/explain_contributions.png)

Pour mesurer l’apport réel de chaque composante en inférence, nous calculons deux indicateurs par langue :
- la **corrélation avec la prédiction finale** (`r_pred`) ;
- la **perte par ablation** (`1 - r(complet, sans composante)`), qui mesure à quel point la prédiction change lorsqu’on retire cette composante (pour `transfer` en anglais, son repli phrase-par-phrase `transfer_sent` est retiré simultanément).

Principaux résultats observés :
- **Anglais, Valence** : `transfer` (`r_pred = 0,870`, perte `0,047`), `emobank` (`r_pred = 0,819`, perte `0,044`) et `vader` (`r_pred = 0,748`, perte `0,036`) portent l’essentiel de l’information, devant `warriner` (`0,668`, perte `0,007`) et `nrc` (`0,755`, perte `0,00001`).
- **Anglais, Éveil** : `emobank` est le pilier (`r_pred = 0,768`, perte `0,134`), suivi d’`intensity` (`0,583`, perte `0,069`) et de `transfer` (`0,684`, perte `0,059`).
- **Français, Valence et Éveil** : le pont `bridge` domine la prédiction (`r_pred = 0,973` en valence, perte `0,052` ; `r_pred = 0,983` en éveil, perte `0,542` si on le retire), complété par le lexique natif `fr_nrc` (poids 0,25 ; `r_pred = 0,798` en valence, `0,499` en éveil).

## 3. Anatomie du pont français (`FrenchBridge`)

![Variables les plus importantes du pont français](../reports/figures/explain_bridge_importance.png)

Dans `models/ensemble_v6.joblib`, `FrenchBridge` transfère le modèle anglais vers le français via des colonnes partagées (sans aucune colonne de réaction du public), avec une fidélité hors pli mesurée de **0,920 en valence** (74 variables) et **0,761 en éveil** (47 variables). L’importance par gain LightGBM montre que le pont s’appuie sur des marqueurs linguistiques interprétables :
- **Valence (top 5 = 72,5 % du gain)** : `nrc_V_mean` (`nrc`, 42,9 %), `nrc_V_q90` (`nrc`, 11,5 %), `ctx_extreme_negative_fraction` (`ctx`, 10,1 %), `nrc_V_max` (`nrc`, 4,8 %) et `en_negation_density` (`en`, 3,3 %), complétés par des traits natifs français (`native_negations_density` 2,5 %, `native_question_sentence_fraction` 1,2 %).
- **Éveil (top 5 = 58,9 % du gain)** : `ctx_valence_abs_neutral_q90` (`ctx`, 29,4 %, intensité émotionnelle des passages marqués), `nrc_A_q90` (`nrc`, 9,8 %), `en_exclamation_sentence_fraction` (`en`, 9,4 %), `nrc_A_mean` (`nrc`, 8,5 %) et `nrc_A_max` (`nrc`, 5,7 %).

## 4. Prédictions agrégées sans texte (moyenne et IC à 95 %)

![Prédictions agrégées sans texte par parlement et par longueur](../reports/figures/explain_aggregates.png)

Aucun extrait de discours ni nom de parlementaire n’est conservé. Les moyennes prédites sur `[0, 1]` restent centrées et cohérentes entre parlements et longueurs :
- **Par parlement** :
  - `assemblee` (`n = 2 443`) : valence `0,482 ± 0,003`, éveil `0,527 ± 0,003`
  - `senat` (`n = 2 498`) : valence `0,477 ± 0,003`, éveil `0,517 ± 0,003`
  - `uk_commons` (`n = 2 613`) : valence `0,506 ± 0,004`, éveil `0,500 ± 0,001`
  - `us_congress` (`n = 2 446`) : valence `0,513 ± 0,003`, éveil `0,498 ± 0,001`
- **Par tranche de longueur** :
  - `1-14 mots` (`n = 3 410`) : valence `0,477 ± 0,003`, éveil `0,522 ± 0,003`
  - `15-49 mots` (`n = 2 344`) : valence `0,500 ± 0,003`, éveil `0,497 ± 0,002`
  - `50-149 mots` (`n = 2 715`) : valence `0,504 ± 0,003`, éveil `0,507 ± 0,001`
  - `150+ mots` (`n = 1 531`) : valence `0,509 ± 0,004`, éveil `0,513 ± 0,002`

L’absence de dérive monotone de l’éveil avec la longueur confirme l’efficacité du débiaisage des pics et du choix des variables.
