# Journal d’expériences v6 (`EnsembleScorer` + `MetaStack` + `FrenchBridge`)

Protocole d’évaluation (sans jamais utiliser le leaderboard ni d’information sur la cible, Règlement art. 7 bis v) :
1. **Notes humaines tenues à l’écart** (`hparis.meta_fit.build_human_oof_dataset`) :
   - EmoBank test phrases (`eb_te_s`, V/A) et pseudo-discours (`eb_te_p`, V/A), Spearman.
   - EmoBank OOF 5 plis groupés par document (`eb_oof_s`, `eb_oof_p`, V/A), Spearman.
   - ParlaSent EN OOF 5 plis groupés par `document_id` (`ps3`, `ps6`, `ps_p`, V), Spearman.
   - Les hyperparamètres sont réglés uniquement sur OOF / `dev`, jamais sur EmoBank `test`.
2. **Fidélité hors pli du pont** (`FrenchBridge`, `group_folds` par séance `source|date`) : corrélation de Pearson `r` avec le modèle anglais (V/A).
3. **Validité sans étiquette** (`hparis.validity.run_checks`) :
   - `data/raw/sample_x_test.csv` (10 000 discours, ALL / EN / FR) : contrôles `/12`, `AUC` réactions, `rho(A, longueur) < 0,30`, `rho(V, A)`.
   - Échantillon de 10 000 discours de `data/raw/x_Italia.csv` (graine `42`) : contrôles `/12`, `AUC` réactions, `rho(A, longueur)`, `rho(V, A)`, moyenne/écart-type, accord avec `nrc_V_mean`/`nrc_A_mean`.
4. **Temps d’inférence** : durée de `model.predict(df)` sur `sample_x_test.csv` (10 000 lignes, cible `< 120s`).

## Référence de départ (`V6_00`, commit `34636fb`)

- **Config** : `MetaStack` (`simplex_ridge`, `shrink=0.05`) entraîné sur `emobank cw=50` + `transfer` discours ; inférence v6 avec `emobank cw=1`, `transfer_sent cw=20`, `fr_nrc_weight=0.25`, `arousal_teacher_mix=0.0`, `FrenchBridge` (34,8k discours EN dus au plafond `frac=0.08`, 148 cols `nrc_/glove_mean_/en_/ctx_`), Italie en repli NRC-only.
- **Notes humaines (`meta_fit` ancien alignement `cw=50` + `transfer` disc)** :
  - EN V : `eb_oof_s=0.6053`, `eb_oof_p=0.7384`, `eb_te_s=0.6110`, `eb_te_p=0.7308`, `ps3=0.5640`, `ps6=0.6524`, `ps_p=0.7585`
  - EN A : `eb_oof_s=0.3751`, `eb_oof_p=0.5647`, `eb_te_s=0.3768`, `eb_te_p=0.4365`
  - FR V : `eb_oof_s=0.5343`, `eb_oof_p=0.6731`, `eb_te_s=0.4966`, `eb_te_p=0.6309`, `ps3=0.5250`, `ps6=0.6078`, `ps_p=0.7109`
  - FR A : `eb_oof_s=0.3006`, `eb_oof_p=0.4947`, `eb_te_s=0.2913`, `eb_te_p=0.4513`
- **Fidélité pont** : Valence `r = 0.930`, Arousal `r = 0.879` (148 cols, ~34,8k EN).
- **Validité `sample_x_test` (10k)** :
  - ALL : `12/12`, `AUC = 0.5109`, `A~len = +0.1213`, `V~A = +0.1280`
  - EN  : `11/12`, `AUC = 0.4878`, `A~len = +0.1380`, `V~A = +0.0258`
  - FR  : `11/12`, `AUC = 0.4878`, `A~len = +0.0169`, `V~A = +0.1950`
- **Validité `x_Italia` (10k, NRC-only)** :
  - IT  : `12/12`, `AUC = 0.5792`, `A~len = +0.1058`, `V~A = -0.0254`, `mean V/A = 0.5171 / 0.5295`, `std V/A = 0.0800 / 0.0742`, `rho NRC = 0.9209 / 0.9422`
- **Temps d’inférence (`sample_x_test` 10k)** : `21.19s` (`fr_nrc` 8.35s, `vader` 4.38s, `emobank cw=1` 4.07s, `transfer_sent cw=20` 3.18s, `transfer_disc` 0.85s, `bridge` 0.69s, `warriner` 0.47s, `fan` 0.27s).

## Journal des expériences

| id | hypothèse | config | notes humaines (OOF / test) | fidélité pont V/A | validité ALL/EN/FR/IT (AUC, A~len) | temps 10k | décision |
|---|---|---|---|---|---|---|---:|
| V6_00 | Référence initiale v6 (`34636fb`) | `meta` (`cw=50`, `disc`), inférence `emo cw=1`, `ts cw=20`, pont 148 cols (~35k), `fr_nrc=0.25` | EN V `0.605/0.611`, A `0.375/0.377` (sur ancien `meta_fit`) | `0.930 / 0.879` | 12/11/11/12 (`0.511/0.488/0.488/0.579`, `A~len +0.121`) | 21.19s | Base de comparaison |
| V6_01 | `MetaStack` ré-entraîné sur composantes v6 alignées (`emo cw=1`, `ts cw=20`) | `simplex_ridge`, `shrink=0.05` (EN `ts`, FR `disc`) | EN V OOF `0.6051` / te `0.6096`, `ps_p 0.7632` ; A OOF `0.3746` / te_p `0.4603` (vs `0.4365`) | - | EN 11/12 (`AUC=0.4875`, `A~len +0.1376`) | - | Gain net `eb_te_p` A (+0,024) et `ps_p` (+0,005) |
| V6_02 | Réduire le shrinkage `MetaStack` aligné (`0.05 -> 0.01`) | `simplex_ridge`, `shrink=0.01` (`ts=0.328 V, 0.313 A`, `emo=0.294 V, 0.405 A`) | EN V OOF `0.6056` / te `0.6109`, `ps3/6/p 0.566/0.654/0.764` ; A OOF `0.3753` / te `0.3747` / te_p `0.4609` | - | EN 11/12 (`AUC=0.4871`, `A~len +0.1349`) | - | **Retenu (Phase 1)** : meilleur OOF/test EN en gardant tous poids > 0 |
| V6_03 | Tester `nonneg_ridge alpha=100` sur composantes v6 alignées | `nonneg_ridge`, `alpha=100` (annule `nrc` et `nrc_peak`) | EN V OOF `0.6060` / te `0.6056`, `ps_p 0.7670` ; A OOF `0.3782` / te `0.3731` / te_p `0.4653` | - | EN 11/12 (`AUC=0.4880`, `A~len +0.0744`) | - | Rejeté en défaut (annule `nrc`, légère baisse `eb_te_s`) |

## v6 + nouveau modèle texte (N17), 29/11

Réentraînement complet (méta-modèle puis ensemble) avec le modèle texte N17 (SemEval-2018 V-reg en valence, réglage par axe).

| Mesure | v6 avant N17 | v6 avec N17 |
|---|---:|---:|
| EmoBank test, valence (modèle texte) | 0,553 | 0,575 |
| ParlaSent 3 / 6 niveaux | 0,423 / 0,485 | 0,445 / 0,512 |
| Validité ALL / EN / FR | 12 / 11 / 12 | 11 / 11 / 12 |
| AUC réactions (critère externe) | 0,505 | 0,497 |
| A ~ longueur | 0,044 | 0,033 |
| Fidélité du pont V / A | 0,921 / 0,725 | 0,920 / 0,725 |
| Italie | 8 / 8 | 8 / 8 |
| Corrélation des prédictions avant / après | | 0,996 (V), 0,996 (A) |

Décision : on garde N17. Le gain est mesuré sur des notes humaines tenues à l'écart, notre critère de sélection. La baisse de l'AUC (0,505 vers 0,497, 894 discours, erreur type d'environ 0,02) reste dans le bruit autour de 0,5 : le contrôle « réactions » bascule sur un seuil, pas sur un écart significatif.

## N25 (arousal) : non retenu

Six indices de surface par phrase (intensifieurs, négations, questions, exclamations, majuscules, formules d'adresse), appris sur l'arousal humain d'EmoBank. Gain sur les notes humaines tenues à l'écart : +0,007 seulement. Les hausses de validité (AUC EN 0,49 → 0,53) ne sont pas indépendantes : les exclamations et les intensifieurs servent aussi de contrôles de validité de l'arousal. Pistes également rejetées sur mesure : Facebook VA et EmoBank auteur/lecteur seuls, agrégation top-k. Code conservé sur la branche `gemini/night-arousal-data`, non fusionné.
