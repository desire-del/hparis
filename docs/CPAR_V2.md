# CPAR V2 : ranking par paires, un modèle par axe

*28/11 · code : [src/hparis/cpar.py](../src/hparis/cpar.py), [src/hparis/rankmodel.py](../src/hparis/rankmodel.py)
(`fit_soft`), [src/hparis/validity.py](../src/hparis/validity.py), [scripts/cpar.py](../scripts/cpar.py) ·
tableau complet généré : [reports/cpar_results.md](../reports/cpar_results.md) (lignes JSON détaillées :
`reports/cpar/results.jsonl`).*

```
python scripts/cpar.py cache        # split groupé + paires k-NN (une fois, ~3 min)
python scripts/cpar.py diag         # redondance des familles, couverture, baselines directes
python scripts/cpar.py run A0 A6s   # variantes ; 1 ligne de résultats + 1 fichier de soumission chacune
```

Aucune donnée externe, aucun modèle pré-entraîné, rien n'est appris sur le test. Le test ne sert qu'à
prédire et à calculer le proxy de validité à partir de ses features (jamais de labels).

## 1. Protocole de validation (fait en premier)

- **Split groupé.** 5 % des discours du train sont mis de côté par hash du texte normalisé : toutes les
  copies d'un texte tombent du même côté. Le split est fait avant de construire les paires, et aucune paire
  ne mélange train et validation (testé).
- **Proxy de réactions (`validity.py`).** On mesure si les discours suivis d'une réaction (interruption,
  applaudissements, rires) ont un score plus élevé que ceux qui n'en ont pas. L'AUC est calculée dans une même
  strate parlement × décile de longueur, puis moyennée **à poids égal par parlement** (`auc_any_bal`).
  Les colonnes de réaction sont réservées : jamais en entrée, jamais en supervision (testé).
- **Fuite trouvée.** `parenthesis_density` a une corrélation de rang de 0,99 avec
  `native_bracketed_stage_density` : c'est l'indice des didascalies. Il était dans les entrées du xview V1
  soumis. Il est réservé dans CPAR V2. **Décision d'équipe à prendre** : l'ajouter à `REACTION_COLS`.
- **Méta-validation sur les 4 fichiers déjà notés.** On vérifie que le proxy classe ces fichiers comme le
  leaderboard (les scores LB servent seulement à juger le proxy) :

| Fichier | CCC A (LB) | `auc_any_bal` | corr. avec l'A de M1 | CCC V (LB) | AUC V |
|---|---|---|---|---|---|
| m1_affect | 0,34 | 0,612 | 1 | 0,43 | 0,579 |
| rank_xview | 0,23 | 0,601 | 0,28 | 0,49 | 0,474 |
| textlex | 0,16 | 0,556 | 0,09 | 0,30 | 0,540 |
| nrc brut | 0,11 | 0,586 | 0,08 | – | 0,539 |

  - **Arousal.** Les réactions retrouvent 3 rangs sur 4 (seuls textlex et NRC brut sont inversés).
    La corrélation avec M1 classe les 3 autres fichiers comme le leaderboard, mais elle repose sur EmoBank :
    elle sert **à la lecture seulement**, jamais à l'entraînement.
  - **Valence.** Les réactions classent les fichiers à l'envers (xview, le meilleur au LB, a l'AUC la plus
    basse) : **pas de proxy de réactions pour la valence.** On utilise le leave-one-view-out à la place.
- **Leave-one-view-out (LOVO).** Une famille est retirée à la fois de la supervision et des entrées, puis on
  mesure si le modèle retrouve ses préférences sur les paires de validation.

## 2. Diagnostics de la supervision (`cpar.py diag`)

Corrélations de Spearman entre familles, effet de la longueur retiré :

| | arousal L–C | L–R | C–R | valence L–C | L–R | C–R |
|---|---|---|---|---|---|---|
| ρ partiel | 0,28 | 0,05 | 0,15 | **0,73** | 0,21 | 0,22 |

- **Arousal.** Il n'y a pas de facteur commun aux trois familles : les poids par triades dégénèrent (L 0,05,
  R 0,02). La famille rhétorique R se corrèle à **0,42** avec l'A de M1, NRC A à 0,08.
- **Valence.** L et C partagent NRC (0,73). Les triades surestiment donc L et C et écrasent R : c'est la
  dépendance qu'on craignait.
- **Couverture des paires.** Le vote dur V1 garde 28 % (A) et 37 % (V) des paires ; les préférences souples
  en gardent 84 %.
- **Graphe des paires.** 88 composantes connexes, dont 4 qui correspondent aux 4 parlements. Les écarts de
  niveau entre parlements ne sont donc pas identifiés par le ranking.

## 3. Résultats

Paramètres communs : 4 M de paires par époque, 3 époques, graine 42, MLP 128-64 en numpy, calibration
sur l'échelle cible des fichiers déjà notés. Dans chaque fichier `cpar_<id>_*.csv`, l'axe non modélisé est
copié de la référence (V de xview 0,49, A de M1 0,34) : son CCC est déjà connu.

**Arousal**

| id | supervision → entrées | prefs | val_acc | `auc_any_bal` | corr. M1 (lecture) | corr. NRC |
|---|---|---|---|---|---|---|
| A0 | experts V1 → entrées xview V1 | dur | 0,820 | 0,597 | **0,302** | 0,51 |
| direct uniforme | (sans réseau) | – | – | 0,594 | 0,325 | 0,64 |
| A10 / A12 | L → C+R+G | dur / souple | 0,957 / 0,962 | 0,594 / 0,589 | 0,08 / 0,06 | 0,91 / 0,93 |
| A11 / A13 | C → L+R+G | dur / souple | 0,976 / 0,893 | 0,600 / 0,593 | −0,01 / 0,08 | 0,20 / 0,37 |
| A3s | R → L+C+G | souple | 0,750 | 0,574 | **0,454** | 0,04 |
| A4s | L+C → R+G | souple | 0,832 | 0,585 | 0,129 | 0,69 |
| A5s | L+R → C+G | souple | 0,946 | 0,587 | 0,152 | 0,91 |
| **A6s** | C+R → L+G | souple | 0,875 | **0,616** | 0,178 | 0,41 |
| A8s | L+C+R → G | souple | 0,821 | 0,595 | 0,170 | 0,62 |
| X2 (A) | comme A0, 2 sorties | dur | 0,813 | 0,600 | 0,281 | 0,48 |

**Valence** (pas de proxy de réactions valide ; LOVO = concordance avec la famille retirée)

| id | supervision → entrées | prefs / poids | val_acc | LOVO | corr. M1 | corr. xview soumis |
|---|---|---|---|---|---|---|
| V10 | experts V1 → entrées xview V1 | dur | 0,842 | – | 0,598 | 0,973 |
| V11 | L+C+R → G | souple / uniforme | 0,881 | – | 0,543 | 0,827 |
| V12q / V12t | L+C+R → G | souple / qualité, triades | 0,886 / 0,875 | – | 0,532 / 0,540 | 0,825 / 0,814 |
| VoR dur / souple | L+C → G (R retiré) | – | 0,888 / 0,878 | R 0,617 / 0,614 | 0,572 / 0,533 | |
| VoL dur / souple | C+R → G (L retiré) | – | 0,870 / 0,830 | L 0,838 / 0,837 | 0,530 / 0,508 | |
| X2 (V) | comme V10, 2 sorties | dur | 0,836 | – | 0,608 | 0,971 |

## 4. Décisions (hypothèse par hypothèse)

| Hypothèse | Verdict | Ce qui le montre |
|---|---|---|
| Les préférences souples généralisent mieux | **Non soutenue** | LOVO identique au vote dur (R 0,614 contre 0,617 ; L 0,837 contre 0,838) ; en arousal, A8s est moins bon que A0 |
| Pondérer les experts aide | **Non soutenue** | V12q et V12t ≈ V11 ; les triades sont faussées par la dépendance L–C |
| Séparer les axes aide | **Neutre** | X2 ≈ V10 et A0 (écarts ≤ 0,02 sur tous les critères) |
| Une autre combinaison de vues aide l'arousal | **Non tranché** | A6s a la meilleure AUC de réactions (0,616, au niveau de M1) mais une corrélation faible avec M1 ; A3s fait l'inverse ; les deux proxys se contredisent |
| Le réseau apporte un signal au-delà des experts | **Pas en arousal** | La combinaison directe uniforme égale A0 sur les deux critères |
| C est une vue indépendante de L (arousal) | **Fausse** | A10, sans aucune colonne NRC A, se corrèle à 0,91 avec NRC A : les `ctx_arousal_mean_*` la reconstruisent |

**Non lancés, et pourquoi**
- **Paires inter-parlements (V13), ancrage par parlement (M2, V14).** Ils jouent uniquement sur les écarts
  de niveau entre parlements, qu'aucun critère interne ne mesure (tous les critères sont calculés à
  l'intérieur d'un parlement). Seul le leaderboard peut les juger. Le code M2 est prêt et testé (`lam`).
  M1 (moyenne globale) et M3 (moyenne et dispersion globales) sont annulés par la calibration affine
  finale, donc inutiles.
- **Co-training.** Le cahier des charges le conditionne à des gains aux étapes précédentes, et il n'y en
  a pas.

## 5. Calibration

- **Valence** : 0,491 ± 0,083, estimé par la sonde d'échelle (`scale_probe.py`, deux étalements du même
  classement).
- **Arousal** : 0,4591 ± 0,0566, c'est seulement **l'échelle de NRC brut sur le test, jamais estimée.**
- `m3_v2_aprobe_20261128_1558.csv` est la sonde d'arousal : même classement que M1, écart-type doublé
  (0,1132). Avec son CCC A, `scale_probe.py solve` donne l'étalement optimal. C'est un gain pur de
  calibration, sans changer le classement.
- Une calibration affine croissante ne change pas la corrélation de Pearson. Les autres stratégies
  (robuste, transformation monotone) ne changent que l'échelle ou très peu le classement, et ne valent
  la peine qu'une fois l'échelle A estimée.
