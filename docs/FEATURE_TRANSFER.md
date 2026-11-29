# Rapport de transfert par colonnes (`feature transfer`) avec NRC VAD

Date : 28/11/2026 | Branche : `gemini/feature-transfer` | Verdict : **Validé et intégré comme composante optionnelle (`transfer`)**

## 1. Principe et mise à jour

Le pipeline recalcule sur des corpus anglais annotés par des humains (EmoBank, 10 061 phrases ; ParlaSent EN, 5 200 phrases parlementaires) les familles `nrc_*` (32 colonnes, famille B) et `ctx_*` (28 colonnes, famille H) selon les recettes de `data/raw/Features_dictionary_EN_FR.xlsx`, à l’aide du lexique local NRC VAD v1 (Mohammad 2018, 19 971 mots anglais sur `[0, 1]`, fichier `data/external/nrc_vad/NRC-VAD-Lexicon.txt` ; la traduction automatique française n’est pas utilisée). Un modèle tabulaire entraîné de zéro (RidgeCV, comparé à LightGBM) est ensuite appliqué directement aux discours FR et EN du concours (`sample_x_test.csv`, 10 000 discours) via les colonnes fournies par les organisateurs.

## 2. Fidélité des familles `nrc_*` et `ctx_*` (discours EN uniquement)

Vérification sur les 5 059 discours anglais (`uk_commons`, `us_congress`) de `sample_x_test.csv` (les colonnes FR sont issues d’une traduction non fournie).

### 2.1 Diagnostic clé : écart de version NRC VAD (v1 local vs v2 probable côté organisateurs)

L’audit révèle que les colonnes fournies par les organisateurs présentent une couverture lexicale moyenne de **67,7 %** (contre **36,0 %** avec NRC VAD v1) et des médianes beaucoup plus proches de 0,5 (`nrc_V_median` = 0,536 contre 0,641 en v1 ; `nrc_A_median` = 0,482 contre 0,429). Sur les discours très courts, des mots fréquents absents de NRC VAD v1 (ex. mots-outils ou réponses brèves) sont reconnus par les organisateurs avec des scores cohérents avec NRC VAD v2 (couverture élargie et scores `[-1, 1]` remis sur `[0, 1]`).

En conséquence :
- Au seuil strict `r >= 0.95`, **1 seule colonne sur 60** (`nrc_hit_count_log`, `r = 0.9840`, `rho = 0.9893`) franchit la barre, mais avec un décalage additif systématique (`MAE = 0.604`, lié au facteur ~1,9 sur le nombre de correspondances).
- **27 colonnes sans longueur** dépassent `r >= 0.75` (et `rho` jusqu’à 0,956), avec des corrélations linéaires fortes mais un biais affine (moyenne et dispersion décalées entre v1 et v2).
- L’alignement non supervisé par standardisation (z-score des colonnes sur le corpus d’entraînement d’une part, et sur des discours parlementaires non étiquetés d’autre part via `fit_target_scaler`) annule ce décalage affine entre NRC VAD v1 (phrases) et les colonnes fournies (discours).

### 2.2 Tableau de fidélité sur les 5 059 discours EN (extraits clés)

| Famille / colonne | Pearson `r` | Spearman `rho` | MAE | `MAE / std` | Moy. fournie | Moy. v1 |
|---|---:|---:|---:|---:|---:|---:|
| `nrc_hit_count_log` (longueur, exclue) | 0.9840 | 0.9893 | 0.6040 | 0.5034 | 3.5662 | 2.9622 |
| `nrc_word_coverage` (exclue) | 0.3241 | 0.2435 | 0.3173 | 2.7695 | 0.6767 | 0.3595 |
| `nrc_V_min` / `nrc_V_max` | 0.9223 / 0.9135 | 0.9428 / 0.8865 | 0.0345 / 0.0182 | 0.2015 / 0.1721 | 0.2626 / 0.8788 | 0.2850 / 0.8691 |
| `nrc_D_max` / `nrc_D_min` | 0.9078 / 0.8819 | 0.8719 / 0.8966 | 0.0213 / 0.0315 | 0.1963 / 0.2598 | 0.8751 / 0.2872 | 0.8591 / 0.3072 |
| `nrc_V_mean` / `nrc_V_std` | 0.7595 / 0.8006 | 0.8100 / 0.7974 | 0.0563 / 0.0269 | 1.1213 / 0.7374 | 0.5737 / 0.1407 | 0.6255 / 0.1530 |
| `nrc_A_mean` / `nrc_A_std` | 0.7828 / 0.7451 | 0.7771 / 0.7019 | 0.0310 / 0.0244 | 0.7893 / 0.7484 | 0.4683 / 0.1198 | 0.4455 / 0.1338 |
| `nrc_D_mean` / `nrc_D_std` | 0.7919 / 0.7799 | 0.8029 / 0.6985 | 0.0415 / 0.0236 | 0.8678 / 0.7344 | 0.5609 / 0.1374 | 0.5981 / 0.1503 |
| `nrc_V_q90` / `nrc_V_fraction_below_040` | 0.8250 / 0.7827 | 0.7896 / 0.8395 | 0.0449 / 0.0413 | 0.5963 / 0.4524 | 0.7614 / 0.0797 | 0.7978 / 0.0990 |
| `nrc_A_fraction_above_060` / `nrc_A_max` | 0.7868 / 0.8216 | 0.8222 / 0.8161 | 0.0584 / 0.0510 | 0.6561 / 0.3528 | 0.1145 / 0.7743 | 0.1572 / 0.7294 |
| `ctx_negative_high_arousal_fraction` | 0.9066 | 0.9561 | 0.0198 | 0.4353 | n/a | n/a |
| `ctx_valence_std_high_arousal` | 0.8885 | 0.8914 | 0.0292 | 0.2755 | n/a | n/a |
| `ctx_arousal_mean_positive` / `negative` | 0.8283 / 0.7825 | 0.8065 / 0.7703 | 0.0232 / 0.0468 | 0.4034 / 0.4345 | n/a | n/a |
| `ctx_valence_abs_neutral_q90` | 0.8227 | 0.8164 | 0.0429 | 0.6399 | n/a | n/a |
| `ctx_after_question_valence_mean` | 0.8108 | 0.7726 | 0.0102 | 0.2536 | n/a | n/a |
| `ctx_extreme_negative_fraction` | 0.8077 | 0.8687 | 0.0258 | 0.4151 | n/a | n/a |
| `ctx_negation_scope_hit_fraction` | 0.8033 | 0.9194 | 0.0167 | 0.2391 | n/a | n/a |
| `ctx_positive_high_arousal_fraction` | 0.7947 | 0.8444 | 0.0392 | 0.5783 | n/a | n/a |
| `ctx_before_exclamation_arousal_mean` | 0.7597 | 0.6667 | 0.0001 | 0.0255 | n/a | n/a |

Les 61 colonnes structurelles/classes fermées des familles A, F et G vérifiées lors de la phase 1 (`r >= 0.9719`) ne sont pas requises par le modèle retenu (ajouter la ponctuation dégrade l’AUC de réaction au transfert).

## 3. Scores humains avant et après NRC VAD (EmoBank et ParlaSent EN)

- **EmoBank** : entraînement sur `train + dev` (9 061 phrases), évaluation sur `test` (1 000 phrases).
- **ParlaSent EN** : CV 5 plis groupée par `document_id` (5 200 phrases, dont 2 600 à 6 niveaux). Pour la combinaison EmoBank + ParlaSent (valence), ParlaSent est remis sur l’échelle moyenne/écart-type d’EmoBank dans chaque pli, avec évaluation hors pli stricte sur ParlaSent et sur `test` pour EmoBank.

| Configuration | Colonnes | Modèle | EmoBank test V | EmoBank test A | ParlaSent 3 niv. | ParlaSent 6 niv. |
|---|---|---|---:|---:|---:|---:|
| Avant NRC (phase 1, meilleur) | `all_61` / `no_len_57` | LGBM / Ridge | 0.2629 | 0.2664 | 0.2647 (OOF) | 0.2771 (OOF) |
| Ensemble actuel (`emobank_tfidf` / `warriner` / combo) | texte brut EN | TF-IDF + lex. | n/a | n/a | n/a | 0.49 / 0.44 / **0.55** |
| EmoBank seul + NRC VAD | `r75` (27 cols) | Ridge | 0.4661 | 0.2826 | 0.4888 (0-shot) | 0.5728 (0-shot) |
| EmoBank seul + NRC VAD | `r75` (27 cols) | LightGBM | 0.5034 | 0.2873 | 0.4941 (0-shot) | 0.5790 (0-shot) |
| ParlaSent seul + NRC VAD | `r75` (27 cols) | Ridge / LGBM | n/a | n/a | 0.4924 / 0.5061 | 0.5750 / 0.5786 |
| **Combiné EB+PS V, EB A** | **`r75` (27 cols)** | **Ridge** | 0.4664 | 0.2826 | 0.4917 (OOF) | **0.5755** (OOF) |
| Combiné EB+PS V, EB A | `r75` (27 cols) | LightGBM | 0.5108 | 0.2873 | 0.5160 (OOF) | 0.5928 (OOF) |
| **Combiné EB+PS V, EB A (défaut intégré)** | **`nolen58` (58 cols)** | **Ridge** | **0.4925** | **0.2899** | **0.4951** (OOF) | **0.5737** (OOF) |
| Combiné EB+PS V, EB A | `nolen58` (58 cols) | LightGBM | 0.5135 | 0.3052 | 0.5198 (OOF) | 0.5961 (OOF) |
| Combiné EB+PS V, EB A | `core21` (21 cols, sans min/max) | Ridge | 0.4687 | 0.2830 | 0.4898 (OOF) | 0.5765 (OOF) |

Gain massif avec NRC VAD : **+0,23 de Spearman sur EmoBank V** et **+0,30 sur ParlaSent 6 niveaux** (0,574 à 0,596, dépassant nettement la combinaison texte `emobank_tfidf + warriner` à 0,55).

## 4. Transfert sur `sample_x_test.csv` (colonnes fournies, FR et EN)

Application sur les 10 000 discours (5 059 EN, 4 941 FR), comparée à `models/ensemble.joblib`.

| Modèle / combinaison | Périmètre | Contrôles OK | Conv. | AUC réaction (> 0,5) | `rho(V, A)` | `rho(V, len)` | `rho(A, len)` | Corr. Ens. V | Corr. Ens. A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ensemble actuel (réf.)** | ALL | **12/12** | 8/8 | 0.5084 | +0.154 | +0.235 | +0.259 | 1.000 | 1.000 |
| Ensemble actuel (réf.) | EN / FR | 10/12 / 10/12 | 8/8 / 6/8 | 0.4765 / 0.5604 | +0.035 / +0.251 | +0.010 / +0.273 | +0.390 / +0.146 | 1.000 | 1.000 |
| **Ridge `nolen58` Z-aligné (seul)** | ALL | **12/12** | 8/8 | **0.5641** | +0.108 | -0.072 | +0.172 | +0.634 | +0.550 |
| Ridge `nolen58` Z-aligné (seul) | EN / FR | **11/12** / **12/12** | 7/8 / **8/8** | **0.5076** / 0.5594 | +0.000 / +0.188 | -0.194 / -0.058 | +0.067 / +0.116 | +0.702 / +0.573 | +0.621 / +0.525 |
| **Ridge `nolen58` Z-aligné (50/50 + Ens.)** | ALL | **12/12** | 8/8 | **0.5478** | +0.185 | +0.114 | +0.242 | +0.916 | +0.852 |
| Ridge `nolen58` Z-aligné (50/50 + Ens.) | EN / FR | **11/12** / **12/12** | 8/8 / **8/8** | 0.4934 / **0.5691** | +0.016 / +0.282 | -0.096 / +0.149 | **+0.229** / +0.147 | +0.922 / +0.899 | +0.871 / +0.863 |
| **Ridge `nolen58` Z-aligné (composante `EnsembleScorer`)** | ALL | **12/12** | 8/8 | **0.5284** | +0.176 | +0.124 | +0.281 | +0.945 | +0.960 |
| Ridge `nolen58` Z-aligné (composante `EnsembleScorer`) | EN / FR | 10/12 / **12/12** | 8/8 / **8/8** | 0.4823 / **0.5712** | +0.016 / +0.292 | -0.036 / +0.129 | +0.349 / +0.168 | +0.984 / +0.903 | +0.986 / +0.950 |
| Ridge `core21` brut (seul, sans min/max) | ALL / EN / FR | **12/12** / **12/12** / **12/12** | 8/8 partout | **0.5759** / **0.5272** / **0.5770** | +0.235 / +0.031 / +0.343 | +0.076 / -0.126 / +0.099 | +0.260 / +0.193 / +0.209 | +0.733 | +0.473 |
| Ridge `r75` Z-aligné (50/50 + Ens.) | ALL / EN / FR | **12/12** / **11/12** / **12/12** | 8/8 partout | **0.5583** / 0.4968 / **0.5899** | +0.195 | +0.097 | +0.296 | +0.923 | +0.854 |
| LightGBM `nolen58` Z-aligné (50/50 + Ens.) | ALL | 11/12 | 8/8 | 0.4870 | +0.103 | +0.090 | +0.157 | +0.912 | +0.814 |
| Ridge `r75 + nrc_hit_count_log` (50/50 + Ens.) | ALL | 11/12 | 8/8 | 0.5588 | +0.201 | +0.089 | **+0.305** (échoue) | +0.921 | +0.839 |

Enseignements clés :
1. **Ridge surclasse LightGBM au transfert** : malgré un léger avantage de LightGBM sur les phrases courtes (0,596 vs 0,574), ses seuils d’arbres sont fragiles face au décalage v1/v2 et phrases/discours (AUC réaction chute à 0,487, 11/12). Ridge transfère proprement sur ALL, EN et FR.
2. **Exclusion des colonnes de longueur indispensable** : réintroduire `nrc_hit_count_log` fait dépasser le seuil `|rho(A, len)| < 0,30` (+0,305, passage à 11/12). Sans longueur (`nolen58`), le biais de longueur sur la valence est divisé par deux (+0,235 -> +0,124) et `rAlen` reste sous 0,30.
3. **Amélioration nette sur FR sans dégrader EN** : ajouté comme composante `"transfer"` dans `EnsembleScorer`, `Ridge nolen58` (Z-aligné) fait passer FR de **10/12 à 12/12** (contrôles convergents de 6/8 à 8/8, AUC réaction de 0,5604 à **0,5712**), maintient ALL à **12/12** (AUC de 0,5084 à **0,5284**) et améliore légèrement EN (AUC 0,4765 -> 0,4823, `rAlen` 0,390 -> 0,349).

## 5. Intégration réalisée

- `src/hparis/features_repro.py` : reproduction des 60 colonnes `nrc_*` et `ctx_*` depuis le texte anglais + NRC VAD v1 (`load_nrc_vad`, `extract_nrc_ctx`, presets `NRC_CTX_NOLEN_COLS`, `NRC_R75_COLS`, `NRC_21_COLS`).
- `src/hparis/transfer.py` : classe `TransferScorer` (`fit`, `fit_target_scaler`, `predict`, `save`, `load`) et CLI `python -m hparis.transfer [--features nolen58|r75|core21]`. Modèle sauvegardé dans `models/transfer.joblib` (gitignoré). Temps d’inférence mesuré sur 10 000 lignes : **18,4 ms**.
- `src/hparis/ensemble.py` : composante optionnelle `transfer` dans `EnsembleScorer` (désactivée par défaut : `transfer=None`, `build_default(use_transfer=False)` ; rétrocompatible avec `models/ensemble.joblib` existant). Lors de `EnsembleScorer.fit(df)`, `fit_target_scaler(df)` est automatiquement appelé sur les discours d’entraînement non étiquetés.
- `tests/test_transfer.py` : tests unitaires synthétiques couvrant `extract_nrc_ctx`, `TransferScorer` et l’intégration optionnelle dans `EnsembleScorer`. `pytest -q` (36 passed) et `ruff check src tests` passent.

## 6. Recommandation et limites

- **Recommandation** : activer la composante `transfer` (`Ridge nolen58` Z-aligné via `EnsembleScorer.fit`) lors du prochain ré-entraînement de l’ensemble, en particulier pour doter les discours français d’un vrai signal supervisé humain (EmoBank + ParlaSent) exploitant les colonnes NRC/CTX traduites.
- **Limites** :
  1. Le décalage de version entre NRC VAD v1 (local, 19 971 mots) et les colonnes fournies (couverture ~68 %, cohérente avec NRC VAD v2) rend indispensable l’alignement non supervisé (`fit_target_scaler`) et favorise les modèles linéaires régularisés au détriment des arbres.
  2. ParlaSent n’annote que la valence : l’arousal du modèle de transfert reste appris uniquement sur EmoBank (`rho = 0,29`), bien qu’il améliore nettement l’AUC de réaction de l’hémicycle (0,564 seul, 0,528 en composante d’ensemble).
  3. Les colonnes `nrc_*`/`ctx_*` françaises dépendent de la qualité de la traduction anglaise fournie par les organisateurs, qui n’est pas directement auditable.
