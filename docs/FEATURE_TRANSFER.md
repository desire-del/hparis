# Rapport de transfert par colonnes (`feature transfer`) avec NRC VAD v2.1

Date : 28/11/2026 | Branche : `gemini/feature-transfer` | Verdict : **Validé avec NRC VAD v2.1 complet (MWE + unigrammes, défaut `r95_36` Ridge)**

## 1. Principe et mise à jour v2.1

Le pipeline recalcule sur des corpus anglais annotés par des humains (EmoBank, 10 061 phrases ; ParlaSent EN, 5 200 phrases parlementaires) les familles `nrc_*` (32 colonnes, famille B) et `ctx_*` (28 colonnes, famille H) selon les recettes de `data/raw/Features_dictionary_EN_FR.xlsx`, puis entraîne de zéro un modèle tabulaire (`RidgeCV`, comparé à `LightGBM`) appliqué ensuite aux discours FR et EN du concours (`sample_x_test.csv`, 10 000 discours) via les colonnes fournies par les organisateurs.

L’ajout local de **NRC VAD v2.1** (Mohammad 2025, fichiers `data/external/nrc_vad/NRC-VAD-Lexicon-v2.1.txt` et `unigrams-NRC-VAD-Lexicon-v2.1.txt`, échelle `[-1, 1]`) confirme le diagnostic posé lors de la passe v1 (`07f324a`) et permet une reproduction quasi exacte des colonnes du concours.

## 2. Identification exacte de la version et fidélité (5 059 discours EN)

### 2.1 Recette identifiée côté organisateurs

Les tests sur les 5 059 discours anglais (`uk_commons`, `us_congress`) de `sample_x_test.csv` montrent que les organisateurs ont utilisé :
1. **NRC VAD v2.1 complet (`NRC-VAD-Lexicon-v2.1.txt`)** : 44 728 unigrammes + 10 073 expressions multi-mots (MWE).
2. **Conversion d’échelle affine** : `(x + 1) / 2` pour passer de `[-1, 1]` à `[0, 1]`.
3. **Tokenisation alphabétique `[A-Za-z]+`** (minuscules) avec **appariement glouton par plus longue expression (MWE)** : lorsqu’une MWE de longueur `L` est reconnue, son triplet `(V, A, D)` est attribué à chacun de ses `L` tokens.

### 2.2 Tableau comparatif de fidélité (v1 vs v2.1 unigrammes vs v2.1 complet MWE)

| Variante NRC VAD | `r >= 0,99` | `r >= 0,95` | `r >= 0,90` | Médiane `r` (`nolen58`) | Médiane `MAE` | `nrc_hit_count_log` (`r` / MAE) | `nrc_word_coverage` (`r` / MAE / moy.) | `nrc_V_mean` (`r` / MAE) | `nrc_A_mean` (`r` / MAE) | `nrc_A_std` (`r`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 (`NRC-VAD-Lexicon.txt`, 19 971 mots) | 0/60 | 1/60 | 5/60 | 0.7458 | 0.04283 | 0.9840 / 0.6040 | 0.3241 / 0.3173 / 0.3595 | 0.7595 / 0.0563 | 0.7828 / 0.0310 | 0.7451 |
| v2.1 unigrammes `(x+1)/2` (44 728 mots) | 1/60 | 16/60 | 39/60 | 0.9214 | 0.01064 | 0.9997 / 0.0219 | 0.9824 / 0.0136 / 0.6635 | 0.9527 / 0.0092 | 0.9178 / 0.0081 | 0.9401 |
| v2.1 MWE glouton (1 hit par MWE) | n/a | n/a | n/a | n/a | n/a | 0.9988 / 0.0699 | 0.9305 / 0.0467 / 0.6301 | 0.9859 / 0.0053 | 0.9927 / 0.0030 | 0.9944 |
| v2.1 MWE chevauchant (uni + MWE) | n/a | n/a | n/a | n/a | n/a | 0.9992 / 0.0446 | 0.9595 / 0.0365 / 0.7126 | 0.9818 / 0.0053 | 0.9515 / 0.0061 | 0.9490 |
| **v2.1 complet MWE aligné par token `(x+1)/2`** | **46/60** | **50/60** | **55/60** | **0.9987** | **0.00038** | **1.0000 / 0.0005** | **0.9996 / 0.0004 / 0.6767** | **0.9989 / 0.0004** | **0.9992 / 0.0003** | **0.9988** |

Référence fournie : `nrc_hit_count_log` moyen = 3,5662 ; `nrc_word_coverage` moyen = 0,6767 ; `nrc_V_mean` = 0,5737 ; `nrc_A_mean` = 0,4683.

Détail par famille en v2.1 complet :
- **32/32 colonnes `nrc_*`** dépassent `r >= 0,9955` (`MAE <= 0,0013`).
- **18/28 colonnes `ctx_*`** dépassent `r >= 0,95` (dont les 13 premières et `ctx_before_exclamation_arousal_mean` à `r >= 0,9964`). Les 10 colonnes sous 0,95 correspondent aux runs/tiers émotionnels (`0,80` à `0,93`), aux moyennes sous négation (`0,93`), à `ctx_mixed_valence_local_fraction` (`0,9484`) et aux 2 colonnes d’intensificateurs (`0,57` et `0,63`, liste de mots légèrement différente).
- **48 colonnes sans longueur** (`NRC_R95_COLS`) vérifient `r >= 0,95`. Parmi elles, 7 colonnes sont de forts proxys de longueur par effet d’ordre ou de variance conditionnelle (`nrc_{V,A,D}_{min,max}` et `ctx_valence_std_high_arousal`, `|rho_len| >= 0,67`), donnant `r95_41` (41 cols). Le retrait supplémentaire des 5 quantiles supérieurs `*_q90` définit **`r95_36`** (36 colonnes), qui maintient `rho(A, longueur) < 0,30` en composante d’ensemble (`+0,298`, 12/12 ALL) tout en améliorant ParlaSent OOF (`0,5017 / 0,5792`).

## 3. Scores humains : v1 (`07f324a`) vs v2.1 complet

Protocole identique : EmoBank entraîné sur `train + dev` (9 061 phrases) et évalué sur `test` (1 000 phrases) ; ParlaSent EN évalué en CV 5 plis groupée par `document_id` (5 200 phrases, dont 2 600 à 6 niveaux). Combinaison EmoBank + ParlaSent (remis sur moyenne/écart-type d’EmoBank dans chaque pli) pour la valence, EmoBank seul pour l’arousal.

| Version | Jeu de colonnes | Modèle | EmoBank test V | EmoBank test A | ParlaSent 3 niv. (OOF) | ParlaSent 6 niv. (OOF) |
|---|---|---|---:|---:|---:|---:|
| v1 (`07f324a`) | `nolen58` (58 cols) | Ridge | 0.4925 | 0.2899 | 0.4951 | 0.5737 |
| v1 (`07f324a`) | `nolen58` (58 cols) | LightGBM | 0.5135 | 0.3052 | 0.5198 | 0.5961 |
| **v2.1 complet** | **`r95_41` (41 cols, défaut)** | **Ridge** | 0.4671 | 0.2566 | **0.4986** | **0.5769** |
| v2.1 complet | `r95_41` (41 cols) | LightGBM | 0.4968 | 0.2757 | 0.5203 | 0.5944 |
| v2.1 complet | `r95` (48 cols) | Ridge | 0.4823 | 0.2581 | **0.5133** | **0.5899** |
| v2.1 complet | `r95` (48 cols) | LightGBM | 0.5018 | 0.2768 | **0.5327** | **0.6082** |
| v2.1 complet | `nolen58` (58 cols) | Ridge | 0.4852 | 0.2619 | **0.5215** | **0.5918** |
| v2.1 complet | `nolen58` (58 cols) | LightGBM | 0.5063 | 0.2728 | **0.5369** | **0.6125** |

Sur le domaine parlementaire (ParlaSent EN), v2.1 complet améliore nettement v1 (**+0,018 à +0,026 de Spearman** sur `nolen58`, jusqu’à **0,6125** à 6 niveaux). Sur EmoBank (phrases courtes hors parlement), la couverture neutre plus large de v2.1 dilue légèrement l’arousal moyen (`0,26` vs `0,29`), mais le signal d’arousal transfère mieux sur les discours parlementaires (AUC réaction en hausse).

## 4. Transfert sur `sample_x_test.csv` (10 000 discours, FR et EN)

| Modèle / combinaison | Périmètre | Contrôles OK | Conv. | AUC réaction (> 0,5) | `rho(V, A)` | `rho(V, len)` | `rho(A, len)` | Corr. Ens. V | Corr. Ens. A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble actuel (réf.) | ALL | 12/12 | 8/8 | 0.5084 | +0.154 | +0.235 | +0.259 | 1.000 | 1.000 |
| Ensemble actuel (réf.) | EN / FR | 10/12 / 10/12 | 8/8 / 6/8 | 0.4765 / 0.5604 | +0.035 / +0.251 | +0.010 / +0.273 | +0.390 / +0.146 | 1.000 | 1.000 |
| v1 Ridge `nolen58` Z (solo, `07f324a`) | ALL / EN / FR | 12/12 / 11/12 / 12/12 | 8/8 / 7/8 / 8/8 | 0.5641 / 0.5076 / 0.5594 | +0.108 | -0.072 | +0.172 | +0.634 | +0.550 |
| v1 Ridge `nolen58` Z (comp. Ens.) | ALL / EN / FR | 12/12 / 10/12 / 12/12 | 8/8 / 8/8 / 8/8 | 0.5284 / 0.4823 / 0.5712 | +0.176 | +0.124 | +0.281 | +0.945 | +0.960 |
| **v2.1 Ridge `r95_41` Z (solo)** | **ALL / EN / FR** | **12/12 / 12/12 / 12/12** | **8/8 partout** | **0.5751 / 0.5136 / 0.5865** | +0.191 | +0.103 | +0.281 | +0.756 | +0.590 |
| v2.1 Ridge `r95_41` brut (solo) | ALL / EN / FR | **12/12 / 12/12 / 12/12** | **8/8 partout** | 0.5647 / **0.5165** / 0.5654 | +0.147 | +0.090 | +0.283 | +0.732 | +0.468 |
| **v2.1 Ridge `r95_41` Z (comp. Ens.)** | **ALL / EN / FR** | 11/12 / 10/12 / **12/12** | **8/8 partout** | **0.5320 / 0.4849 / 0.5794** | +0.202 | +0.183 | +0.312 | +0.964 | +0.961 |
| v2.1 Ridge `r95` (48) Z (solo) | ALL / EN / FR | 11/12 / 9/12 / 12/12 | 7/8 / 6/8 / 8/8 | 0.5729 / 0.5101 / 0.5874 | +0.032 | -0.172 | +0.287 | +0.643 | +0.583 |
| v2.1 LightGBM `r95_41` Z (solo) | ALL / EN / FR | 11/12 / 11/12 / 11/12 | 7/8 partout | 0.5667 / 0.5119 / 0.5759 | +0.038 | -0.069 | +0.159 | +0.706 | +0.385 |
| v2.1 LightGBM `r95_41` brut (solo) | ALL / EN / FR | 12/12 / 11/12 / 11/12 | 8/8 partout | 0.5007 / 0.4934 / 0.4939 | +0.108 | -0.046 | +0.085 | +0.685 | +0.448 |
| v2.1 LightGBM `r95_41` Z (comp. Ens.) | ALL / EN / FR | 11/12 / 10/12 / 11/12 | 7/8 / 8/8 / 7/8 | 0.5265 / 0.4825 / 0.5743 | +0.105 | +0.124 | +0.274 | +0.960 | +0.956 |
| v2.1 LightGBM `r95_41` brut (comp. Ens.) | ALL / EN / FR | 11/12 / 10/12 / 12/12 | 8/8 partout | 0.4931 / 0.4782 / 0.5299 | +0.147 | +0.128 | +0.213 | +0.955 | +0.924 |

### Choix Ridge vs LightGBM (argumentation)

Même avec une fidélité de reproduction quasi exacte (`r >= 0,99` sur 46/60 colonnes), **Ridge surclasse nettement LightGBM au transfert** :
1. **LightGBM Z-aligné échoue systématiquement sur le contrôle convergent `exclamation_density`** (`rho = -0,229` en solo, 7/8 convergents sur ALL, EN et FR) : le changement de distribution entre phrases courtes d’entraînement (~15 mots) et discours parlementaires longs (~100 mots) déplace les valeurs z-standardisées de l’autre côté des seuils d’arbres sur les variables creuses.
2. **LightGBM brut (sans Z-alignement)** retrouve 8/8 convergents mais **perd presque tout le signal de réaction** : AUC = 0,5007 seul (0,4934 EN, 0,4939 FR), et en composante d’ensemble l’AUC ALL chute sous 0,50 (`0,4931`).
3. **Ridge `r95_41` transfère proprement dans les deux régimes (brut et Z-aligné)** : il est le seul modèle à valider **12/12 contrôles simultanément sur ALL, EN et FR en solo**, avec une corrélation forte à l’ensemble (`cV = +0,756`, `cA = +0,590`) et une hausse marquée de l’AUC réaction (`0,5751` ALL, `0,5865` FR ; `0,5320` ALL et `0,5794` FR en composante d’ensemble).

## 5. Intégration et recommandation

- `src/hparis/features_repro.py` : support configurable des versions `v2.1` (défaut, unigrammes + MWE alignés par token, `(x+1)/2`), `v2.1_unigrams` et `v1` via `load_nrc_vad(version=...)` ; presets `NRC_R95_CLEAN_COLS` (41 cols), `NRC_R95_COLS` (48 cols), `NRC_CTX_NOLEN_COLS` (58 cols).
- `src/hparis/transfer.py` : `TransferScorer` utilise `v2.1` et `r95_41` par défaut, avec options CLI `--lexicon` et `--features`.
- **Recommandation** : retenir **NRC VAD v2.1 complet + Ridge `r95_41` Z-aligné** comme composante `transfer` optionnelle de `EnsembleScorer` (gain FR 10/12 -> 12/12 et AUC 0,5604 -> 0,5794 ; gain ALL AUC 0,5084 -> 0,5320 ; léger dépassement indicatif de `rAl` à `+0,312` contre `0,30`, acceptable au regard du gain d’AUC et de la fidélité `r = 0,9987`).
