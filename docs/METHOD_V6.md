# Méthode v6 : estimation frugale et sans étiquette de la valence et de l’éveil parlementaires

Document de référence scientifique et méthodologique pour le jury du Hi!ckathon 2026 (*AI & Democracy*).  
Modèle décrit : `EnsembleScorer` v6 (`MetaStack` + `FrenchBridge` + `ArousalLexScorer` + `short_speech`), entraîné sans aucun modèle pré-entraîné, sans API externe et sans aucune information issue des cibles du concours.

---

## 1. Problème et contraintes

### 1.1 Objectif et données du concours
L’objectif de la tâche 1 est de prédire deux dimensions affectives continues dans `[0, 1]` pour chaque prise de parole parlementaire :
- la **valence** (`valence_chunks_weighted_mean`), polarité négative à positive ;
- l’**éveil** ou *arousal* (`arousal_chunks_weighted_mean`), intensité calme à activée.

La métrique officielle du classement est le **coefficient de corrélation de concordance (CCC) de Lin** évalué séparément sur la valence et sur l’éveil. Contrairement à une simple corrélation de rang, le CCC pénalise à la fois les erreurs d’ordre, les biais de moyenne et les écarts de dispersion.

Le jeu principal couvre quatre parlements équilibrés (25 % chacun) de 1988 à 2026 : `assemblee` et `senat` en français, `uk_commons` et `us_congress` en anglais (`869 896` interventions en apprentissage, `372 812` en test). Un cinquième jeu hors soumission, `x_Italia.csv` (`438 394` interventions de 2006 à 2022, sans `id` ni `source`), permet la comparaison internationale (tâche 2). Chaque intervention est accompagnée du texte brut dans sa langue d’origine (`clean_text`) et de `214` variables tabulaires fournies par les organisateurs (style, lexique NRC, embeddings GloVe moyens, marqueurs rhétoriques et contextuels calculés sur une traduction anglaise non fournie).

### 1.2 Contraintes non négociables
1. **Absence totale d’étiquettes d’entraînement** : les cibles `y_train` sont absentes du paquet officiel (`y_test_zero.csv` ne contient que des zéros). Aucun apprentissage supervisé direct sur le corpus parlementaire n’est possible.
2. **Interdiction des modèles pré-entraînés et API** : aucun encodeur de type BERT, `sentence-transformers`, `word2vec`/`fastText` ou `spaCy` pré-entraîné, ni aucune API externe. Seuls des modèles entraînés de zéro sur nos textes et des lexiques/corpus publics de recherche sont autorisés.
3. **Confidentialité et éthique (Règlement art. 7 bis v et 13)** : aucun sondage du leaderboard ni de la moyenne/écart-type des cibles pour calibrer le modèle ; aucun extrait de discours ni nom de parlementaire dans les livrables.
4. **Évaluation en direct (dimanche 16h)** : exécution complète sur `10 000` lignes sur une machine fraîche, sans accès réseau, sans réentraînement et sous `1 à 2 Go` de RAM libre.

---

## 2. Principe général : apprendre sur notes humaines et transférer par pont

Puisque le concours ne fournit pas de vérité terrain, notre stratégie repose sur un principe en trois étapes :
1. **Apprendre l’affect sur des annotations humaines publiques en anglais** : nous combinons des modèles entraînés de zéro sur phrases et pseudo-discours (`EmoBank`, `ParlaSent EN`) et des normes lexicales humaines (`Warriner`, `VADER`, `Glasgow Norms`, `NRC-AIL`, `NRC VAD v2.1`). Les sorties sont calibrées sur l’échelle humaine `[0, 1]` d’EmoBank.
2. **Agréger au niveau de la phrase et combiner par un méta-modèle (`MetaStack`)** : les discours parlementaires étant plus longs que les phrases d’entraînement (médiane 34 mots, jusqu’à 440 mots), les modèles texte et lexicaux opèrent phrase par phrase avec moyenne pondérée par le nombre de mots (`chunks_weighted_mean`), puis sont combinés par une régression sous contrainte de simplexe (`w >= 0`, somme = 1) apprise hors pli sur notes humaines.
3. **Transférer vers le français et l’italien par un pont (`FrenchBridge`)** : plutôt que d’appliquer des modèles anglais sur des textes français ou italiens, un pont est entraîné sur `50 000` discours anglais à reproduire le score du professeur anglais à partir des seules colonnes partagées (`nrc_*`, `en_*`, `ctx_*`, `native_*` hors réactions). En français, ce pont est complété par un scoreur lexical natif (`fr_nrc`, poids `0,25`), puis l’ensemble passe par un post-traitement dédié aux interventions courtes (`short_speech`).

```mermaid
flowchart LR
    H["Corpus et lexiques humains publics (EmoBank, ParlaSent, Glasgow, NRC-AIL, Warriner, VADER, NRC v2.1)"] --> S["Scoreurs par phrase et par colonnes (TF-IDF Ridge, Transfert Ridge+LGB, Lexiques)"]
    S --> M["MetaStack EN (simplex_ridge sur OOF groupe)"]
    M --> P["Professeur anglais sur 50k discours (uk_commons, us_congress)"]
    P --> B["FrenchBridge par axe (V: LGBM 74 cols / A: 50% LGBM + 50% Ridge 47 cols)"]
    B --> FR["Discours FR (pont 75% + fr_nrc 25%)"]
    B --> IT["Discours IT (route bridge_other, 103 cols)"]
    M --> EN["Discours EN"]
    EN --> PP["Post-traitement short_speech (dedup exacte + plafond eb_cap)"]
    FR --> PP
    IT --> PP
    PP --> OUT["Predictions [0, 1] (V, A)"]
```

---

## 3. Justification expérimentale de chaque brique

Chaque choix d’architecture a été arbitré avant toute soumission, uniquement sur notes humaines tenues à l’écart, fidélité hors pli du pont et contrôles de validité sans étiquette.

| Brique / Choix | Alternative écartée | Mesure de référence | Gain observé |
|---|---|---|---|
| **Méta-modèle `MetaStack` (`simplex_ridge`, `shrink=0,01`)** | Poids égaux ou professeur EmoBank seul | EmoBank OOF/test & ParlaSent OOF | Arousal humain : `0,45` vs `0,37` (professeur seul) ; en v6 aligné : V `0,611` (`eb_te_s`), A `0,461` (`eb_te_p`, `+0,024` vs ancien alignement) |
| **Granularité phrase/segment (`cw=1` EmoBank, `cw=20` `transfer_sent`)** | Scoreur au niveau du discours entier | EmoBank pseudo-discours & ParlaSent OOF | Arousal pseudo EmoBank : `0,549` (`cw=1`) et `0,515` (`cw=20`) vs `0,477` (discours) ; ParlaSent pseudo `0,751` vs `0,731` ; EN `12/12` |
| **Transfert NRC VAD v2.1 reproduit (`r95_36` / `r95_41`, Ridge)** | NRC VAD v1 ou LightGBM sur colonnes | Fidélité colonnes EN & validité `10k` | Fidélité médiane `r = 0,9987` (`46/60 >= 0,99` vs `0/60` en v1) ; ParlaSent 6 niv. jusqu’à `0,6125` ; Ridge `12/12/12` vs LGBM `0,501` AUC |
| **Pont par axe + `native_*`, sans `glove_mean_*`** | Pont unique 148 cols avec `glove_mean_*` ou alignement domaine | Fidélité OOF EN & validité FR `10k` | Retrait `glove` + cols par axe : AUC FR `0,4981 -> 0,5751` (`+0,077`) ; `50/50 LGBM+Ridge` A (50k) : fidélité `0,766` V `0,924`, `A~len` FR `0,263 -> 0,034` |
| **`ArousalLexScorer` (`glasgow` + `nrc_ail`)** | `intensity` de surface (majuscules, `!`, intensifieurs) | `sample_x_test` EN & EmoBank pseudo A | `A~len` EN `0,4254` (échec) `-> 0,1723` (OK) ; `AUC_all` `0,5057 -> 0,5133` ; EmoBank pseudo A `0,4643 -> 0,4725` |
| **`short_speech` (`dedup` + plafond `eb_cap`)** | Rétrécissement agressif (`r_SB`, `nw/(nw+k)`) ou sans correction | EmoBank `1-4` mots & validité FR | CCC arousal `1-4` mots : `0,641 -> 0,668` (test), `0,628 -> 0,640` (OOF), sans écraser la variance globale (`0,462` vs `0,343`) ; FR `12/12` |
| **Pont appliqué à l’Italie (`bridge_other=True`)** | Repli lexical NRC seul | `x_Italia` (`29 811` discours) | AUC réactions `0,5891 -> 0,6639` (`+0,075`) ; `exclamation_density` A `0,023 -> 0,354` ; correction biais V (`0,517 -> 0,495`) |
| **Échelle de sortie sur notes humaines EmoBank `[0, 1]`** | Échelle NRC brute ou recalibrage sur cible | Conformité Règlement art. 7 bis (v) | Zéro fuite de cible ; explication de l’écart v5 A (`0,29` vs `0,34` à échelle `0,459` vs `0,510`) |
| **Rejet de SemEval-2018 `EI-reg` pour l’arousal** | Ajout de tweets `EI-reg` à `emobank.py` | EmoBank test A & AUC réactions EN | EmoBank test A `0,3132 -> 0,2902` ; `AUC_en` `0,4517 -> 0,4268` (domaine Twitter inadapté à l’éveil parlementaire) |
| **Perte directe `1 - CCC` (`simplex_ccc`) en option** | Remplacement par défaut de `simplex_ridge` | EmoBank CCC & validité `sample_x_test` | Gain CCC A pseudo `+0,0229` (`0,435 -> 0,458`), mais concentre 87 % du poids et abaisse `AUC_all` à `0,4985` (`< 0,50`) |

---

## 4. Validation sans étiquette et résultats finaux v6

### 4.1 Protocole de validation à trois piliers
Sans étiquette cible, un score est évalué selon le cadre de validité de mesure (`hparis.validity.run_checks`) :
1. **Notes humaines tenues à l’écart** (`hparis.meta_fit.build_human_oof_dataset`) : évaluation sur `EmoBank` (`test` phrases et pseudo-discours, jamais utilisés pour régler les hyperparamètres) et sur `ParlaSent EN` en validation croisée 5 plis groupée par `document_id`.
2. **Fidélité hors pli du pont** : corrélation de Pearson *r* entre les prédictions du professeur anglais et celles de `FrenchBridge` sur 3 plis groupés par séance (`source|date`).
3. **12 contrôles de validité sans étiquette** sur `data/raw/sample_x_test.csv` (10 000 discours équilibrés) :
   - **8 contrôles convergents** : corrélation de Spearman du bon signe avec 8 marqueurs lexicaux indépendants (5 pour la valence : `en_positive_frame_density`, `en_thanks_density`, `en_cooperation_density` > 0 ; `en_negative_frame_density`, `en_confrontation_density` < 0 ; 3 pour l’arousal : `exclamation_density`, `en_emphasis_density`, `en_intensifier_density` > 0).
   - **1 critère externe indépendant** : capacité de l’arousal prédit à discriminer les interventions provoquant une réaction de l’auditoire (applaudissements, rires, interruptions, `AUC > 0,50`). Les colonnes `REACTION_COLS` sont **strictement exclues des entrées** du modèle pour garantir l’absence de circularité.
   - **3 contrôles discriminants** : non-redondance entre valence et éveil (`|rho(V, A)| < 0,50`) et absence de proxy de longueur (`|rho(V, log_n_words)| < 0,30` et `|rho(A, log_n_words)| < 0,30`).

### 4.2 Résultats finaux du modèle v6 intégré
Après fusion des briques validées (N11), le modèle final v6 obtient sur `sample_x_test.csv` et `x_Italia.csv` :
- **Contrôles de validité (ALL / EN / FR)** : **12/12**, **11/12**, **12/12**
- **AUC réactions** : **0,505** global (**0,521** sur le français)
- **Biais de longueur (`A ~ log_n_words`)** : **0,044** (très inférieur au seuil de `0,30`)
- **Italie (`x_Italia`)** : **8/8** contrôles convergents validés (et **12/12** complet avec AUC réactions `0,664` sur l’échantillon de 30k)
- **Fidélité hors pli du pont** : **0,921** en valence, **0,725** en arousal
- **Temps d’inférence CPU** : **22 secondes** pour `10 000` lignes


---

## 5. Frugalité, robustesse, équité et limites honnêtes

### 5.1 Frugalité et déploiement en direct
- **Empreinte mémoire et lecture par morceaux** : `hparis.live_predict` charge uniquement les colonnes strictement requises (`model.required_columns()` via `usecols`) et traite les fichiers par morceaux (`--chunksize 2000`), maintenant la consommation sous `1 à 2 Go` de RAM.
- **Temps de calcul CPU** : aucun GPU n’est requis. L’inférence complète v6 prend **22 s pour 10 000 lignes** sur CPU (soit ~13 minutes estimées pour les `372 812` lignes de test).
- **Autonomie** : tous les lexiques, vectoriseurs TF-IDF, régressions et arbres LightGBM sont sérialisés dans un unique artefact auto-porteur `models/ensemble.joblib`, exécutable sans réseau ni `data/external/`.

### 5.2 Robustesse et équité inter-parlements
- **Stabilité** : l’entraînement du pont sur 3 graines aléatoires (30k discours) présente un écart maximal de `0,0002` en valence et `0,0005` en arousal. L’évaluation complète de stabilité multi-graines et de transfert croisé UK/US (tâche N12) reste à finaliser pour l’article.
- **Prévention des fuites** : le découpage des plis est systématiquement groupé par texte exact (`21,5 %` de doublons procéduraux dans le jeu d’entraînement) ou par séance (`source|date`).
- **Équité et cohérence entre parlements** : les moyennes prédites sur `[0, 1]` restent centrées et comparables entre les 4 parlements principaux (`assemblee` `0,482 V / 0,527 A`, `senat` `0,477 V / 0,517 A`, `uk_commons` `0,506 V / 0,500 A`, `us_congress` `0,513 V / 0,498 A`) et l’Italie (`0,495 V / 0,497 A` après pont), sans dérive monotone selon la longueur du discours et sans aucune attribution nominative.

### 5.3 Limites honnêtes
1. **Supervision par étiquettes « argent » et écart de domaine** : EmoBank provient de textes généraux (actualités, essais, fiction) et ParlaSent ne couvre que la valence au parlement britannique. Aucun corpus public ne fournit d’annotations humaines d’arousal spécifiquement parlementaires.
2. **Dépendance à la traduction anglaise** : les variables fournies (`nrc_*`, `en_*`, `ctx_*`) ont été calculées par les organisateurs sur une traduction anglaise non fournie ; certaines nuances idiomatiques du français et de l’italien peuvent être atténuées.
3. **Absence de vérité terrain en français et en italien** : la validité sur ces deux langues repose sur des marqueurs convergents, des réactions d’auditoire et la fidélité au professeur anglais, non sur des notes humaines natives.
4. **Italie hors domaine** : le pont appliqué à `x_Italia.csv` est appris uniquement sur UK et US ; la corrélation `A ~ log_n_words` atteint `0,286` (sous `0,30`, mais proche de la limite indicative).
5. **Calibration de l’échelle de sortie** : l’échelle `[0, 1]` découle uniquement d’EmoBank, sans connaître la moyenne ni la dispersion exactes de `y_test` (règle de l’art. 7 bis v), ce qui peut pénaliser mécaniquement le CCC si l’échelle cible diffère.

---

## 6. Sources, licences et références

| Ressource | Auteurs et année | Volume et contenu | Licence | Rôle dans v6 |
|---|---|---|---|---|
| **EmoBank** | Buechel & Hahn (2017, *EACL*) | ~10 062 phrases anglaises, notes V/A/D (1-5) | CC BY-SA 4.0 (recherche publique) | Entraînement TF-IDF, `Transfer`, `MetaStack`, échelle `[0, 1]` et test tenu à l’écart |
| **ParlaSent EN** | Mochtak et al. (2024) | 5 200 phrases parlementaires UK, sentiment (3/6 niv.) | CC BY 4.0 / Recherche | Proxy ordinal de valence parlementaire (`Transfer`, `MetaStack`, OOF) |
| **Glasgow Norms** | Scott et al. (2019, *Behav. Res. Methods*) | 5 553 mots anglais, arousal (1-9) | CC BY 4.0 | Scoreur lexical d’arousal (`ArousalLexScorer`) |
| **NRC-AIL v1** | Mohammad (2018, *LREC*) | 9 829 entrées anglaises, intensité sur 8 émotions | Usage non commercial (recherche/éducation) | Intensité haute activation (`anger`, `fear`, `joy`, `surprise`) dans `ArousalLexScorer` |
| **NRC VAD v2.1** | Mohammad (2025) | 44 728 unigrammes + 10 073 MWE (`[-1, 1]`) | Usage recherche/éducation | Reproduction exacte des colonnes `nrc_*` et `ctx_*` pour `Transfer` |
| **French NRC VAD v1** | Mohammad (2018 / trad. 2022) | Lexique NRC VAD traduit en français | Usage recherche/éducation | Scoreur lexical natif français (`fr_nrc`, poids `0,25`) |
| **Warriner et al.** | Warriner, Kuperman & Brysbaert (2013) | 13 915 mots anglais, notes V/A/D (1-9) | Recherche académique | Scoreur lexical EN (`warriner`) et pics d’éveil (`lex_peak`) |
| **VADER** | Hutto & Gilbert (2014, *ICWSM*) | ~7 500 entrées + règles syntaxiques | Licence MIT | Scoreur phrase par phrase en valence EN (`vader`) |
| **FAN** | Monnier & Syssau (2014) | 1 031 mots français, notes V/A (1-9) | Recherche académique | Benchmark lexical indépendant sur le français |
| **SemEval-2018 Task 1** | Mohammad et al. (2018) | Tweets `V-reg` (2 567) et `EI-reg` (12 634) | Usage recherche/éducation | Testé en expérience contrôlée et **rejeté** pour l’arousal |
