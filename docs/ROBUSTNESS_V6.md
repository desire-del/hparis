# Robustesse, équité et transfert du modèle v6

Ce document synthétise les analyses de robustesse, d’équité par sous-groupes, de stabilité et de transfert inter-parlements du modèle `ensemble_v6` (`EnsembleScorer` + `MetaStack` + `FrenchBridge`). Aucune donnée cible du concours n’a été utilisée, et aucun extrait de discours ni nom de parlementaire n’est conservé : seuls des agrégats statistiques sont présentés. Les résultats proviennent de `scripts/run_robustness_v6.py` (appuyé sur `src/hparis/robustness.py`), et les données agrégées sont archivées dans `reports/robust_*_v6.csv`.

---

## 1. Équité et fiabilité par parlement, période et longueur

L’évaluation porte sur l’échantillon de référence `data/raw/sample_x_test.csv` (`n = 10 000` discours, équilibré entre les quatre parlements). Pour chaque sous-groupe, les intervalles de confiance à 95 % sont estimés par 400 rééchantillonnages bootstrap, et les contrôles de validité sans étiquette (`validity.run_checks`) mesurent la cohérence convergente/discriminante (`checks_ok / checks_tot`), l’AUC sur les réactions du public (pour l’éveil, `arousal`) et la corrélation de Spearman avec la longueur du texte (`rho_v_len`, `rho_a_len`, seuil d’alerte `|rho| < 0,30`).

![Équité et distribution des prédictions v6 par sous-groupe](../reports/figures/robust_subgroups_v6.png)

![Validité sans étiquette par sous-groupe](../reports/figures/robust_validity_v6.png)

### Par parlement (`source`)

| Parlement | Effectif (`n`) | Valence moy. [IC 95 %] | Éveil moy. [IC 95 %] | Validité (`ok/tot`) | AUC réactions | `rho(V, len)` | `rho(A, len)` | Statut |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `assemblee` | 2 443 | 0,4815 [0,4782 ; 0,4844] | 0,5185 [0,5159 ; 0,5212] | 12 / 12 | 0,5139 | 0,1538 | -0,0382 | `ok` |
| `senat` | 2 498 | 0,4770 [0,4744 ; 0,4801] | 0,5058 [0,5032 ; 0,5085] | 11 / 12 | 0,4485 | 0,2239 | -0,0055 | `auc_react<=0.5` |
| `uk_commons` | 2 613 | 0,5055 [0,5016 ; 0,5089] | 0,5030 [0,5010 ; 0,5049] | 12 / 12 | 0,5046 | -0,0863 | 0,0447 | `ok` |
| `us_congress` | 2 446 | 0,5132 [0,5097 ; 0,5166] | 0,5140 [0,5119 ; 0,5165] | 10 / 12 | 0,4832 | 0,1104 | 0,0835 | `auc_react<=0.5, low_validity` |

Les distributions restent centrées autour de `0,48 - 0,51` avec des intervalles de confiance serrés (demi-largeur d’environ `0,002` à `0,004`) et une indépendance quasi totale de l’éveil vis-à-vis de la longueur (`|rho_a_len| <= 0,0835`). L’`assemblee` et `uk_commons` passent `12 / 12` contrôles avec une AUC réactions supérieure à `0,50` (`0,5139` et `0,5046`). En revanche, `senat` (`0,4485`) et `us_congress` (`0,4832`, `10 / 12`) restent sous `0,50` sur l’AUC réactions.

### Par période (`decade`)

| Décennie | Effectif (`n`) | Valence moy. [IC 95 %] | Éveil moy. [IC 95 %] | Validité (`ok/tot`) | AUC réactions | `rho(V, len)` | `rho(A, len)` | Statut |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1980s` | 111 | 0,4980 [0,4831 ; 0,5146] | 0,4914 [0,4803 ; 0,5032] | 7 / 11 | - | 0,1102 | 0,0966 | `low_validity` |
| `1990s` | 1 624 | 0,5022 [0,4978 ; 0,5067] | 0,5024 [0,4995 ; 0,5051] | 11 / 12 | 0,4797 | 0,0004 | 0,0425 | `auc_react<=0.5` |
| `2000s` | 2 942 | 0,4947 [0,4918 ; 0,4977] | 0,5105 [0,5080 ; 0,5127] | 12 / 12 | 0,5295 | 0,1774 | 0,0150 | `ok` |
| `2010s` | 3 879 | 0,4954 [0,4928 ; 0,4981] | 0,5135 [0,5115 ; 0,5155] | 11 / 12 | 0,4943 | 0,1803 | 0,0336 | `auc_react<=0.5` |
| `2020s` | 1 444 | 0,4820 [0,4779 ; 0,4858] | 0,5106 [0,5070 ; 0,5141] | 12 / 12 | 0,5097 | 0,2380 | 0,1192 | `ok` |

La stabilité temporelle est satisfaisante des années 1990 aux années 2020 (`|rho_a_len| <= 0,1192`), avec `12 / 12` contrôles validés pour `2000s` et `2020s`. Les années `1980s` affichent `7 / 11` en raison d’un effectif très faible (`n = 111`) et de l’absence de réactions exploitables pour calculer l’AUC.

### Par tranche de longueur (`length_bin`)

| Longueur (mots) | Effectif (`n`) | Valence moy. [IC 95 %] | Éveil moy. [IC 95 %] | Validité (`ok/tot`) | AUC réactions | `rho(V, len)` | `rho(A, len)` | Statut |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `<=10` | 2 497 | 0,4742 [0,4704 ; 0,4776] | 0,5141 [0,5108 ; 0,5177] | 10 / 11 | - | -0,1752 | -0,3464 | `|rho_A_len|>=0.3` |
| `11-30` | 2 277 | 0,4922 [0,4890 ; 0,4953] | 0,5087 [0,5063 ; 0,5111] | 11 / 12 | 0,5628 | 0,0818 | -0,1060 | `ok` |
| `31-100` | 2 735 | 0,5035 [0,5003 ; 0,5070] | 0,5040 [0,5019 ; 0,5060] | 11 / 12 | 0,4871 | -0,0066 | 0,0690 | `auc_react<=0.5` |
| `>100` | 2 491 | 0,5067 [0,5037 ; 0,5095] | 0,5143 [0,5126 ; 0,5159] | 11 / 12 | 0,4353 | 0,0375 | 0,0942 | `auc_react<=0.5` |

Les discours de `11-30` mots obtiennent la meilleure discrimination sur les réactions (`AUC = 0,5628`, statut `ok`). Le point d’attention concerne les interventions très courtes (`<=10` mots), où la corrélation interne avec la longueur atteint `rho(A, len) = -0,3464` (au-delà du seuil `0,30`), traduisant une sensibilité mécanique des statistiques sur très peu de jetons.

---

## 2. Stabilité entre graines du pont (`FrenchBridge`)

Pour tester la reproductibilité du transfert anglais vers français, `FrenchBridge` est réentraîné avec trois graines distinctes (`42`, `123`, `999`) sur un échantillon anglais équilibré (jusqu’à `10 000` discours par parlement UK/US), puis évalué sur les discours français de `sample_x_test.csv`.

### Fidélité hors pli sur l’anglais (`robust_bridge_fidelity_v6.csv`)

| Graine | Fidélité Valence | Fidélité Éveil |
|---:|---:|---:|
| `42` | 0,9155 | 0,7097 |
| `123` | 0,9151 | 0,7100 |
| `999` | 0,9153 | 0,7097 |

L’écart entre graines est inférieur à `0,0004` sur les deux axes.

### Accord deux à deux sur les prédictions françaises (`robust_bridge_seeds_v6.csv`)

| Paire de graines | Axe | Pearson (`r`) | Spearman (`rho`) | MAE |
|---|---|---:|---:|---:|
| `42` vs `123` | Valence | 0,9971 | 0,9954 | 0,0441 |
| `42` vs `999` | Valence | 0,9974 | 0,9961 | 0,0400 |
| `123` vs `999` | Valence | 0,9973 | 0,9957 | 0,0424 |
| `42` vs `123` | Éveil | 0,9991 | 0,9985 | 0,0248 |
| `42` vs `999` | Éveil | 0,9991 | 0,9982 | 0,0241 |
| `123` vs `999` | Éveil | 0,9990 | 0,9983 | 0,0252 |

Les prédictions françaises sont quasi invariantes au choix de la graine (`r >= 0,9971` en valence, `r >= 0,9990` en éveil).

---

## 3. Transfert entre parlements (`UK seul` vs `US seul` vs `Commun`)

Afin de vérifier que le pont ne sur-apprend pas les spécificités d’un seul parlement anglophone, trois variantes de `FrenchBridge` sont apprises : sur `uk_commons` seul (`uk_only`), sur `us_congress` seul (`us_only`) et sur les deux réunis (`joint`).

![Transfert entre parlements et stabilité bootstrap du méta-modèle](../reports/figures/robust_transfer_stability_v6.png)

### Fidélité vis-à-vis du professeur anglais (`robust_cross_parliament_v6.csv`)

| Régime d’entraînement | Évaluation | Axe | Pearson (`r`) | Spearman (`rho`) | Fidélité OOF |
|---|---|---|---:|---:|---:|
| `uk_only` | `uk_commons` | Valence | 0,9828 | 0,9816 | 0,8982 |
| `uk_only` | `us_congress` | Valence | 0,8934 | 0,8810 | 0,8982 |
| `us_only` | `us_congress` | Valence | 0,9888 | 0,9864 | 0,9291 |
| `us_only` | `uk_commons` | Valence | 0,8783 | 0,8760 | 0,9291 |
| `joint` | `uk_commons` | Valence | 0,9714 | 0,9676 | 0,9155 |
| `joint` | `us_congress` | Valence | 0,9744 | 0,9683 | 0,9155 |
| `uk_only` | `uk_commons` | Éveil | 0,8475 | 0,8353 | 0,6830 |
| `uk_only` | `us_congress` | Éveil | 0,6247 | 0,5980 | 0,6830 |
| `us_only` | `us_congress` | Éveil | 0,8713 | 0,8624 | 0,7477 |
| `us_only` | `uk_commons` | Éveil | 0,6081 | 0,5958 | 0,7477 |
| `joint` | `uk_commons` | Éveil | 0,8092 | 0,7890 | 0,7097 |
| `joint` | `us_congress` | Éveil | 0,8351 | 0,8197 | 0,7097 |

Le transfert hors domaine chute modérément en valence (`r = 0,8783 - 0,8934` contre `0,9828 - 0,9888` en domaine) et plus nettement en éveil (`r = 0,6081 - 0,6247` contre `0,8475 - 0,8713`). L’entraînement commun (`joint`) restaure un niveau élevé et équilibré sur les deux parlements (`r = 0,9714` et `0,9744` en valence ; `r = 0,8092` et `0,8351` en éveil).

### Accord des prédictions françaises entre régimes (`robust_cross_parliament_fr_v6.csv`)

| Régime A | Régime B | Axe | Pearson (`r`) | Spearman (`rho`) |
|---|---|---|---:|---:|
| `uk_only` | `us_only` | Valence | 0,9552 | 0,9586 |
| `uk_only` | `joint` | Valence | 0,9896 | 0,9886 |
| `us_only` | `joint` | Valence | 0,9740 | 0,9748 |
| `uk_only` | `us_only` | Éveil | 0,9526 | 0,9275 |
| `uk_only` | `joint` | Éveil | 0,9838 | 0,9727 |
| `us_only` | `joint` | Éveil | 0,9802 | 0,9768 |

Sur le français, même deux ponts appris sur des parlements anglais disjoints (`uk_only` vs `us_only`) conservent un fort accord (`r = 0,9552` en valence, `r = 0,9526` en éveil), et le modèle commun `joint` reste très proche de chacun d’eux (`r >= 0,9740`).

---

## 4. Stabilité des poids du méta-modèle par bootstrap

Le méta-modèle `MetaStack` (`simplex_ridge`, `shrink = 0,05`, `alpha = 100,0`) est réestimé sur 3 rééchantillonnages bootstrap (graines `42`, `123`, `999`) des données humaines hors pli (`build_human_oof_dataset`, `robust_meta_bootstrap_v6.csv`).

| Langue | Axe | Composante | Poids moyen | Écart-type | Min | Max |
|---|---|---|---:|---:|---:|---:|
| `en` | Valence | `emobank` | 0,2971 | 0,0044 | 0,2925 | 0,3013 |
| `en` | Valence | `transfer` | 0,2804 | 0,0102 | 0,2687 | 0,2875 |
| `en` | Valence | `vader` | 0,2471 | 0,0102 | 0,2395 | 0,2587 |
| `en` | Valence | `warriner` | 0,1290 | 0,0113 | 0,1218 | 0,1420 |
| `en` | Valence | `nrc` | 0,0464 | 0,0076 | 0,0379 | 0,0526 |
| `en` | Éveil | `emobank` | 0,3470 | 0,0159 | 0,3353 | 0,3651 |
| `en` | Éveil | `transfer` | 0,2683 | 0,0107 | 0,2565 | 0,2775 |
| `en` | Éveil | `nrc_ail` | 0,1593 | 0,0154 | 0,1442 | 0,1751 |
| `en` | Éveil | `glasgow` | 0,0748 | 0,0076 | 0,0683 | 0,0831 |
| `en` | Éveil | `lex_peak` | 0,0647 | 0,0018 | 0,0626 | 0,0659 |
| `en` | Éveil | `warriner` | 0,0624 | 0,0166 | 0,0446 | 0,0776 |
| `en` | Éveil | `nrc_peak` | 0,0156 | 0,0172 | 0,0005 | 0,0343 |
| `en` | Éveil | `nrc` | 0,0080 | 0,0071 | 0,0000 | 0,0133 |
| `fr` | Valence | `nrc` | 0,5087 | 0,0125 | 0,4957 | 0,5206 |
| `fr` | Valence | `transfer` | 0,4913 | 0,0125 | 0,4794 | 0,5043 |
| `fr` | Éveil | `transfer` | 0,4413 | 0,0078 | 0,4332 | 0,4488 |
| `fr` | Éveil | `nrc` | 0,3044 | 0,0223 | 0,2810 | 0,3252 |
| `fr` | Éveil | `nrc_peak` | 0,2543 | 0,0146 | 0,2415 | 0,2702 |

Tous les poids sont stables d’un tirage à l’autre : l’écart-type maximal est de `0,0172` en anglais (`nrc_peak` en éveil) et de `0,0223` en français (`nrc` en éveil), sans bascule de hiérarchie entre les composantes principales (`emobank`, `transfer`, `vader` en valence EN ; `emobank`, `transfer`, `nrc_ail` en éveil EN).

---

## 5. Limites et précautions d’interprétation

1. **Corrélation et non causalité** : les métriques sans étiquette (AUC sur les réactions du public, corrélations avec la longueur ou entre valence et éveil) mesurent des associations statistiques et non des relations causales. Une AUC modérée ou inférieure à `0,50` dans un sous-groupe peut refléter la rareté des réactions ou un style institutionnel propre à la chambre (ex. `senat`, `us_congress`), et non un défaut causal unique du modèle.
2. **Biais de corpus et déséquilibres** : les quatre parlements diffèrent par la longueur des interventions, les conventions rhétoriques et la couverture temporelle (les années `1980s` ne comptent que `111` discours dans `sample_x_test.csv`). De plus, le pont `FrenchBridge` transfère un professeur anglais vers le français via des variables partagées : si l’entraînement commun UK+US réduit le biais d’un parlement anglophone unique, il suppose une correspondance structurelle entre expression émotionnelle parlementaire anglaise et française.
3. **Absence d’étiquettes cibles du concours** : conformément au règlement, aucune étiquette cible du concours n’est disponible localement. Les performances absolues en CCC sur les données parlementaires ne sont donc pas observées ici : seule la validité interne (stabilité, fidélité du pont, calibration sur corpus humains EmoBank et ParlaSent, contrôles discriminants) est mesurée.
