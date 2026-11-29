# Méthode v7 : professeur neuronal appris de zéro, étiquettes politiques, pont v2 et mélange par langue

Document de référence scientifique et méthodologique pour le jury du Hi!ckathon 2026 (*AI & Democracy*).  
Chaîne décrite : `hparis` v7 (`emobank_neural` + `polit_labels` + `emobank --punctuation` + `bridge_v2` + `v7_mimic` + `v7_blend` / `blend_rule`), entraînée de zéro sans aucun modèle pré-entraîné ni API externe.

---

## 1. Problème et contraintes

### 1.1 Objectif, métrique et corpus
La tâche 1 consiste à prédire deux dimensions affectives continues dans `[0, 1]` pour chaque prise de parole parlementaire :
- la **valence** (`valence_chunks_weighted_mean`), de négative à positive ;
- l’**éveil** ou *arousal* (`arousal_chunks_weighted_mean`), de calme à activé.

La métrique d’évaluation officielle est le **coefficient de corrélation de concordance (CCC) de Lin** calculé séparément sur la valence et sur l’éveil. Contrairement à une simple corrélation de rang, le CCC pénalise conjointement les erreurs d’ordre, les biais de moyenne et les écarts de dispersion.

Le jeu principal couvre quatre parlements équilibrés (25 % chacun) de 1988 à 2026 : `assemblee` et `senat` en français, `uk_commons` et `us_congress` en anglais (`869 896` interventions en apprentissage, `372 812` en test). Un cinquième jeu hors soumission, `x_Italia.csv` (`438 394` interventions de 2006 à 2022, sans `id` ni `source`), permet l’évaluation internationale (tâche 2). Chaque intervention fournit le texte brut dans sa langue d’origine (`clean_text`) et `214` variables tabulaires (style, lexique NRC, embeddings GloVe moyens fournis, marqueurs rhétoriques `en_*` et contextuels `ctx_*` calculés sur une traduction anglaise non fournie).

### 1.2 Contraintes non négociables
1. **Absence d’étiquettes d’entraînement** : les cibles `y_train` sont absentes du paquet officiel (`y_test_zero.csv` ne contient que des zéros). Aucun apprentissage supervisé direct sur le corpus parlementaire du concours n’est possible.
2. **Interdiction des modèles pré-entraînés et API** : aucun encodeur de type BERT, `sentence-transformers`, `word2vec`, `fastText` ou `spaCy` avec modèle pré-entraîné, ni vecteurs GloVe téléchargés, ni API externe. Seuls des modèles entraînés de zéro et des corpus/lexiques publics de recherche sont autorisés.
3. **Échelle indépendante de la cible (Règlement art. 7 bis v)** : l’échelle de sortie découle uniquement des entrées ou de données humaines publiques, sans aucun sondage ni calibrage sur les moments de la cible.
4. **Confidentialité et évaluation en direct** : aucun extrait de discours ni nom de parlementaire dans les livrables ; inférence CPU sur `10 000` lignes sur une machine fraîche, sans réseau, sans réentraînement et sous `1 à 2 Go` de RAM libre.

---

## 2. Principe de la v7

La v7 dépasse l’approche purement lexicale et TF-IDF de la v6 en construisant un **professeur anglais neuronal appris de zéro**, adapté au **discours politique annoté par des humains**, sensible à la **ponctuation**, transféré vers le français par un **pont v2 filtré contre les biais de langue**, maintenu sur une **échelle commune à tous les parlements**, puis combiné dans un **ensemble final** (`V7Blend`) complété par une **règle de mélange par langue**.

### 2.1 Professeur anglais neuronal appris de zéro (`hparis.emobank_neural`)
- **Plongements distributionnels PPMI+SVD** (`WordEmbeddings.fit_ppmi_svd`) : `gensim` étant absent, les vecteurs de mots (300 dimensions) sont appris de zéro par factorisation (`TruncatedSVD` de `scikit-learn`) d’une matrice PPMI (*Positive Pointwise Mutual Information*) construite sur `200 000` discours anglais du concours (`uk_commons` et `us_congress`, `100 000` par source lus par morceaux de `50 000` lignes) complétés par EmoBank `train` et `dev` (`209 061` documents au total). Paramètres : vocabulaire maximal de `35 000` mots (`min_count=5`), fenêtre symétrique de 5 mots pondérée par `1/d`, lissage de contexte `alpha=0,75` (Levy, Goldberg & Dagan, 2015), pondération `U * sqrt(Sigma)` et normalisation L2 (`9 598 872` entrées non nulles, appris en `83,3 s`).
- **Encodage de phrase SIF** (`SIFVectorizer`) : moyenne pondérée par la fréquence `a / (a + p(w))`, retrait de la première composante principale (PC1) apprise sur `train`, puis normalisation L2.
- **Têtes supervisées** : cinq têtes ont été comparées sur EmoBank `dev` (critère Spearman). Le mélange retenu (`e_blend_concat_mlp`) combine `0,85` d’une régression Ridge sur la concaténation TF-IDF (mots 1-2 + caractères 3-5) et vecteurs SIF pondérés, avec `0,15` d’un `MLPRegressor` `(256, 64)` sur vecteurs SIF standardisés. Le modèle final (`DualAxisNeuralModel`, sauvegardé dans `models/emobank_neural.joblib`) est réentraîné sur EmoBank `train + dev` complété par SemEval-2018 `V-reg` (valence uniquement, poids `1,0`).
- **Granularité et échelle brute** (`RatingScaleTeacher` dans `hparis.v7_mimic`) : le professeur est appliqué phrase par phrase (`chunk_words=1`), agrégé par moyenne pondérée par le nombre de mots, et exprimé sur l’échelle brute `(note - 1) / 4` sans écrêtage ni standardisation par langue.

### 2.2 Adaptation au discours politique (`hparis.polit_labels`)
EmoBank étant composé de textes généraux (actualités, fiction, essais), la v7 valide puis intègre deux corpus politiques annotés par des humains :
- **Cochrane et al. (2022)** : `1 020` phrases de la période des questions de la Chambre des communes du Canada (`413` orateurs), notées deux fois par trois codeurs humains en sentiment (valence) et en activation (arousal) sur `[0, 10]`, ramenées à `[1, 5]` par mise à l’échelle min-max apprise uniquement sur les plis d’entraînement.
- **Gennaro & Ash (2022)** : `5 346` jugements par paires (`1 716` paires, `3 368` phrases du Congrès des États-Unis) opposant discours émotionnel et discours cognitif. Un score latent par phrase (type arousal) est estimé de zéro par un modèle de **Bradley-Terry** (itérations MM de Hunter, 2004, avec lissage bayésien), puis standardisé sur l’arousal d’EmoBank.

Seul le membre `concat TF-IDF + SIF + Ridge` (poids `0,85`) est réajusté avec ces étiquettes politiques (`models/emobank_neural_polit.joblib`), tandis que le membre MLP (`0,15`) reste inchangé. Les poids de domaine sont réglés par validation croisée à 5 plis groupés par orateur (`GroupKFold`), sous contrainte que la corrélation de Pearson sur EmoBank `test` ne baisse pas de plus de `0,01` : Cochrane V `0,3`, Cochrane A `0,05`, Gennaro-Ash A `2,0`.

### 2.3 Sensibilité à la ponctuation (`hparis.emobank`, `hparis.v7_mimic`)
Sur les phrases courtes, la ponctuation expressive et les majuscules portent directement l’éveil. L’option `--punctuation` ajoute :
1. une tokenisation `punct_tokenize` conservant `!`, `?`, `...`, `!!` et ajoutant le jeton `__ALLCAPS__` après tout mot d’au moins 2 lettres entièrement en majuscules ;
2. cinq traits explicites standardisés (`PunctuationFeatures` : comptes de `!`, `?`, ellipses, part de mots en majuscules, présence de ponctuation répétée `[!?]{2,}`).

### 2.4 Pont français v2 avec validation adverse (`hparis.bridge_v2`)
Pour noter les discours français (et italiens) sans appliquer un modèle anglais sur du texte non anglais, `bridge_v2` apprend le score brut du professeur anglais sur `150 000` discours anglais (`75 000` par parlement) à partir des seules colonnes tabulaires partagées (jamais les colonnes de réaction).
- **Validation adverse par colonne (`adversarial_auc`)** : sur `20 000` discours anglais et `20 000` français, on mesure l’AUC (repliée dans `[0,5 ; 1]`) de séparation des deux langues par une seule colonne. Toute variable `native_*` dépassant `AUC > 0,70` est écartée comme non comparable entre langues (`6` colonnes retirées sur `179` candidates : `native_nonascii_character_fraction` `0,889`, `native_first_singular_density` `0,751`, `native_address_density` `0,723`, `native_char_punctuation_fraction` `0,718`, `native_sentence_length_skew` `0,706`, `native_long_word_fraction` `0,705`). Les `173` colonnes conservées incluent toutes les variables calculées sur la traduction anglaise (`nrc_*`, `glove_mean_*` fournis, `en_*`, `ctx_*`) et les `native_*` comparables.
- **Régresseur hybride** : LightGBM moyenné avec un `MLPRegressor` `(128, 64)` à arrêt précoce sur entrées et cible standardisées, évalué par `GroupKFold` à 5 plis groupés par séance (`source|date`).

### 2.5 Échelle commune, ensemble final (`v7_blend`) et mélange par langue (`blend_rule`)
- **Échelle commune** : dans `v7_mimic`, aucune standardisation par langue n’est appliquée afin de préserver les écarts réels de niveau entre parlements ; la moyenne brute du professeur est conservée et l’écart-type global sur `sample_x_test` est ramené à celui des notes humaines EmoBank.
- **Ensemble final (`hparis.v7_blend`)** : `V7Blend` standardise chaque composante à l’aide de moments de référence fixes (calculés une seule fois sur les prédictions non étiquetées), combine à poids égaux `v5` et `v7_mimic` en valence (`0,5 / 0,5`) ainsi que `v6` et `v7_mimic` en arousal (`0,5 / 0,5`), puis projette sur l’échelle commune `[0, 1]` (`0,4988 ± 0,0905` en valence, `0,5130 ± 0,0669` en arousal).
- **Règle de mélange par langue (`hparis.blend_rule`)** : lorsque l’on combine l’ensemble direct (`EnsembleScorer`, qui lit les deux langues) avec `v7_mimic` (direct en anglais, indirect via le pont en français), les poids suivent la fiabilité de la voie de lecture : `1 : 1` en anglais, `2 : 1` en français en faveur de l’ensemble direct, avec égalisation des niveaux sur l’échelle commune `(0,50, 0,09)`.

```mermaid
flowchart LR
    C["Corpus EN concours (200k discours)"] --> EMB["Plongements PPMI+SVD (300 dim) + SIF"]
    EB["EmoBank + SemEval V-reg"] --> PROF["DualAxisNeuralModel (0.85 Concat+Ridge + 0.15 MLP)"]
    EMB --> PROF
    POL["Cochrane (2022) + Gennaro & Ash (2022)"] --> PROF
    PUNCT["Ponctuation + __ALLCAPS__"] --> PROF
    PROF --> EN_T["Discours EN : professeur phrase par phrase"]
    EN_T --> BR["Pont v2 (173 cols, AUC native <= 0.70, LGBM + MLP)"]
    BR --> FR_T["Discours FR / IT : prediction sur echelle brute"]
    EN_T --> MIMIC["v7_mimic (echelle humaine EmoBank)"]
    FR_T --> MIMIC
    V5["Ensemble v5"] --> BLEND["V7Blend (V: 0.5 v5 + 0.5 mimic / A: 0.5 v6 + 0.5 mimic)"]
    V6["Ensemble v6"] --> BLEND
    MIMIC --> BLEND
    BLEND --> OUT["Predictions finales [0, 1]"]
```

---

## 3. Choix techniques et justifications expérimentales

Chaque évolution entre la v6 et la v7 a été arbitrée sur des notes humaines tenues à l’écart, la validation croisée groupée et la fidélité hors pli du pont.

| Choix retenu | Alternative écartée | Mesure humaine ou hors pli qui l’a justifié |
|---|---|---|
| **Professeur neuronal `e_blend_concat_mlp` (`PPMI+SVD` + `TF-IDF` + `MLP`)** | TF-IDF + Ridge seul (`a_tfidf_ridge`) ou `MLP` seul (`d_sif_mlp`) | EmoBank `test` V : `0,5917` P / `0,6009` S (vs `0,5569` / `0,5631`) ; A : `0,3686` P / `0,3185` S (vs `0,3600` / `0,3162`). ParlaSent EN hors domaine : **3 niv. `0,5339` S** (vs `0,4279`), **6 niv. `0,6170` S** (vs `0,4925`, soit `+0,1245`). |
| **Adaptation politique Cochrane (V `0,3`, A `0,05`) + Gennaro-Ash (A `2,0`)** | Professeur EmoBank généraliste seul (`emobank_neural.joblib`) | Validation domaine : neuronal bat TF-IDF (`0,6158` vs `0,5086` Cochrane V ; `0,8217` vs `0,7875` GA paire). Après adaptation (CV orateur) : Cochrane V `0,6209 -> 0,7264` S, Cochrane A `0,2660 -> 0,3822` S, GA précision par paire `0,8124 -> 0,8515` (`BT` `0,5706 -> 0,7149` P), avec baisse EmoBank `test` limitée à `<= 0,0073` P. |
| **Tokenisation et traits de ponctuation (`--punctuation`)** | TF-IDF minuscules sans ponctuation | EmoBank `test` A : Spearman `0,3162 -> 0,3363` (`+0,0201`), Pearson `0,3600 -> 0,4506` (`+0,0906`) ; V `0,5631 -> 0,5666` ; ParlaSent 3 niv. `0,4290 -> 0,4333`. |
| **Pont v2 (`173` cols, `AUC native <= 0,70`, `LGBM + MLP`)** | Pont v1 avec toutes les `native_*` ou `LGBM` seul | Fidélité `GroupKFold` 5 plis (`150k` EN) : `0,916` V / `0,839` A avec `LGBM+MLP`, contre `0,909` V / `0,821` A (`LGBM` seul) et `0,909` V / `0,794` A (colonnes v7 antérieures). Retrait de 6 colonnes `native_*` biaisées (`AUC 0,705` à `0,889`). |
| **SemEval-2018 `V-reg` (poids `1,0`) en valence uniquement** | EmoBank seul ou ajout de `EI-reg` en arousal | EmoBank `test` V : `0,5527 -> 0,5748` S ; ParlaSent 6 niv. `0,4845 -> 0,5124` S. En arousal, `EI-reg` dégrade EmoBank `test` (`0,3132 -> 0,2902`) et l’AUC réactions EN (`0,4517 -> 0,4268`). |
| **Normes lexicales `Glasgow` + `NRC-AIL` (`ArousalLexScorer`, v6)** | Trait de surface `intensity` | Correction du biais de longueur EN (`A~log_n_words` `0,4254 -> 0,1723 < 0,30`), hausse EmoBank pseudo-discours A (`0,4643 -> 0,4725`) et `AUC` réactions (`0,5057 -> 0,5133`). |
| **Post-traitement `short_speech` (v6)** | Aucune correction ou rétrécissement fort | EmoBank `1-4` mots CCC arousal : `0,641 -> 0,668` (`test`), `0,628 -> 0,640` (OOF), sans écraser la variance globale. |

---

## 4. Pistes écartées sur mesure

Plusieurs pistes ont été implémentées ou évaluées et volontairement écartées de la chaîne par défaut :
1. **Projection texte français Europarl v7 (`hparis.europarl`)** : `60 000` paires alignées `fr-en` notées en anglais puis apprises de zéro en français (`TfidfVectorizer` + `Ridge`). Bien que la fidélité CV atteigne `0,8500` V / `0,7721` A et l’inférence soit rapide (`5,1 s / 10k`), le registre feutré du Parlement européen dégrade la validité sur les débats nationaux (`AUC` réactions FR `0,3957 < 0,5`, corrélation longueur `-0,2247`, `11/12` contrôles contre `12/12` pour le pont). Conservé en module optionnel uniquement.
2. **Lexique de polarité du Hansard (`hparis.hansard_lex`, Rheault et al. 2016)** : apporte un gain limité sur ParlaSent EN (`+0,01`), reste plat sur EmoBank (`-0,004` sur phrases `test`), mais fait monter la corrélation de la valence française avec la longueur via le pont (`0,180 -> 0,261`, proche du seuil `0,30`). Désactivé par défaut (`--hansard-lex`).
3. **Indices de réaction de l’auditoire (`REACTION_COLS`)** : applaudissements, rires, interruptions et didascalies (`bracketed_stage`, `square_bracket`) sont **strictement exclus des entrées** de tous les modèles et du pont afin d’éviter toute circularité avec notre critère de validation externe (AUC réactions) et de mesurer le discours de l’orateur plutôt que la réaction de la salle.
4. **Corpus affectifs hors domaine (`SemEval-2007`, `GoEmotions`, `Financial PhraseBank`) et `SemEval-2018 EI-reg`** : écartés au profit de corpus continus valence/arousal ou directement parlementaires (`EmoBank`, `ParlaSent EN`, `Cochrane`, `Gennaro & Ash`), car les étiquettes discrètes d’émotions de réseaux sociaux ou de finance transfèrent mal vers l’éveil parlementaire (comme mesuré sur `EI-reg` : baisse de `0,3132` à `0,2902` sur EmoBank `test` A).
5. **Modèle élève tabulaire (`hparis.student`, `student_fit.py`)** : LightGBM distillé sur `150 000` discours à partir des seules colonnes numériques fournies (sans lire le texte, `SURFACE_COLS` standardisées par langue). Il ne remplace pas l’ensemble principal qui lit directement le texte, mais il est conservé comme **plan B ultra-rapide** pour l’évaluation en direct (`~4 s` pour `10 000` lignes).

---

## 5. Frugalité et déploiement CPU

La v7 fonctionne intégralement sur CPU, sans GPU et sans réseau à l’inférence :
- **Apprentissage des plongements PPMI+SVD** (`209 061` documents) : `83,3 s` sur CPU.
- **Inférence professeur neuronal seul (`emobank_neural` / `emobank_neural_polit`)** sur `10 000` discours découpés en phrases : `17,89 s` à `18,0 s`.
- **Inférence complète `V7Blend` (`live_predict --nrows 10000`)** : **`25,33 s`** avec **`525,8 Mo`** de RAM maximale, lecture par morceaux (`--chunksize 2000`) et chargement sélectif via `usecols` (`model.required_columns()`).
- **Plan B `StudentModel`** : `~4 s` pour `10 000` lignes sur les seules colonnes tabulaires.

---

## 6. Limites honnêtes

1. **Arousal dans les transcriptions** : comme le soulignent Cochrane et al. (2022), le texte transcrit capte bien le sentiment (valence) mais capte plus difficilement l’activation vocale et prosodique (arousal). Les plongements PPMI+SVD apportent un gain majeur en valence sur ParlaSent (`+0,1245` Spearman), mais un gain modéré sur l’arousal d’EmoBank (`+0,0086` Pearson).
2. **Taille et portée des étiquettes politiques** : le corpus canadien de Cochrane compte `1 020` phrases et les paires de Gennaro & Ash sont disjointes (le score Bradley-Terry mesure surtout un contraste intra-paire). De plus, cette adaptation spécialise le professeur anglais, sans annotations politiques équivalentes en français.
3. **Validité du pont v2 et réactions en anglais** : sur `sample_x_test`, `v7_mimic` avec `bridge_v2` obtient `11/12` contrôles de validité (ALL, EN et FR), le critère externe d’AUC des réactions restant sous `0,5`. Le pont dépend par construction des variables issues de la traduction anglaise fournie.
4. **Absence de vérité terrain native en français et en italien** : l’évaluation sur ces langues repose sur des marqueurs convergents, la fidélité au professeur anglais et des contrôles discriminants, non sur des annotations humaines natives.
5. **Échelle de sortie** : la moyenne et la dispersion `[0, 1]` proviennent des normes humaines EmoBank et des statistiques de référence des composantes, sans garantie de coïncidence exacte avec la distribution cachée du jeu de test.

---

## 7. Sources, licences et références

| Ressource / Méthode | Auteurs et année | Contenu / Rôle dans v7 | Licence |
|---|---|---|---|
| **EmoBank** | Buechel & Hahn (2017, *EACL*) | ~10 062 phrases EN (V/A/D 1-5) ; entraînement, échelle `[0, 1]`, test tenu à l’écart | CC BY-SA 4.0 |
| **ParlaSent EN** | Mochtak et al. (2024) | 5 200 phrases parlementaires UK (3/6 niv.) ; validation hors domaine | CC BY 4.0 / Recherche |
| **SemEval-2018 Task 1** | Mohammad et al. (2018) | `V-reg` (2 567 tweets) ajouté à la valence ; `EI-reg` écarté pour l’arousal | Usage recherche/éducation |
| **Emotion in Political Speech** | Cochrane, Rheault, Godbout, Whyte, Wong & Borwein (2022, *Political Communication*) | 1 020 phrases Chambre des communes (Canada), sentiment & activation | Données de réplication (usage recherche, non redistribuées) |
| **Emotion and Reason in Political Language** | Gennaro & Ash (2022, *The Economic Journal*) | 5 346 jugements par paires (Congrès US), score latent Bradley-Terry | CC BY 4.0 |
| **Glasgow Norms** | Scott et al. (2019, *Behav. Res. Methods*) | 5 553 mots EN, arousal (1-9) (`ArousalLexScorer`) | CC BY 4.0 |
| **NRC-AIL v1** | Mohammad (2018, *LREC*) | 9 829 entrées EN, intensité sur 8 émotions (`ArousalLexScorer`) | Usage non commercial (recherche/éducation) |
| **NRC VAD v2.1 & French v1** | Mohammad (2025 ; 2018 / trad. 2022) | Lexiques V/A/D EN et FR (`transfer`, `fr_nrc`) | Usage recherche/éducation |
| **Warriner et al.** | Warriner, Kuperman & Brysbaert (2013) | 13 915 mots EN, V/A/D (1-9) (`warriner`, `lex_peak`) | Recherche académique |
| **VADER** | Hutto & Gilbert (2014, *ICWSM*) | ~7 500 entrées + règles syntaxiques (`vader`) | Licence MIT |
| **FAN** | Monnier & Syssau (2014) | 1 031 mots FR, V/A (1-9) (benchmark FR) | Recherche académique |
| **PPMI+SVD / SIF / Bradley-Terry MM** | Levy, Goldberg & Dagan (2015) ; Arora, Liang & Ma (2017) ; Hunter (2004) | Algorithmes implémentés de zéro dans `emobank_neural.py` et `polit_labels.py` | Méthodes publiées |
| **Europarl v7 & Hansard Lexicon** *(écartés par défaut)* | Koehn (2005) ; Rheault et al. (2016) | Pistes optionnelles évaluées et non retenues par défaut | Recherche académique |
