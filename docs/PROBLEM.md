# Formalisation du problème

Sources : présentation d'ouverture (27/11), [règlement](Reglement_Hickathon2026.pdf), welcome doc,
dictionnaire des features, et l'[audit des données](DATA_AUDIT.md). Ce qui n'est écrit nulle part est
marqué **hypothèse** ; les points à faire confirmer sont listés en [section 6](#6-questions-à-poser-aux-organisateurs).

Thème : **AI & Democracy, des discours parlementaires aux insights démocratiques.** Deux tâches.

## 1. Tâche 1 : prédire l'émotionalité d'une intervention (leaderboard)

**Unité statistique.** Une intervention $i$ (une prise de parole) dans un parlement
$s_i \in \{\texttt{assemblee}, \texttt{senat}, \texttt{uk\_commons}, \texttt{us\_congress}\}$ à une date $t_i$.

**Entrées** $x_i = (\text{texte}_i,\ s_i,\ t_i,\ z_i)$ :

| Bloc | Colonnes | Remarques |
|---|---|---|
| Texte | `clean_text` | langue d'origine (FR pour Assemblée/Sénat, EN pour UK/US), 1 à ~440 mots, ≤ 2 760 caractères |
| Méta | `source`, `date` | 4 parlements, 1988 → 2026 |
| Mesures fournies $z_i \in \mathbb{R}^{214}$ | familles A, B, D, F, G, H | voir [audit §4](DATA_AUDIT.md#4-features-fournies) |

**Sortie** $y_i = (v_i, a_i) \in \mathbb{R}^2$ :

- $v_i$ = `valence_chunks_weighted_mean` : tonalité **négative ↔ positive** ;
- $a_i$ = `arousal_chunks_weighted_mean` : intensité **calme ↔ excité**.

Le nom indique un score calculé sur des segments (*chunks*) du discours puis moyenné avec pondération
(**hypothèse** : pondération par la longueur du segment). L'échelle est inconnue tant que `y_train`
n'est pas disponible (**hypothèse** : [0, 1] comme le lexique NRC VAD des features B/H).

**Objectif.** Apprendre $\hat f : x \mapsto (\hat v, \hat a)$ qui minimise la métrique du leaderboard
$\mathcal{L}\big(y, \hat f(x)\big)$ sur les $n_{test} = 372\,812$ interventions du test.

- $\mathcal{L}$ sera **annoncée par les organisateurs** (Art. 7). En attendant, `evaluate.py` utilise la moyenne
  des RMSE des deux cibles, et on suit aussi le R² par cible.
- Données d'apprentissage : $n_{train} = 869\,896$. ⚠️ **Les cibles d'entraînement ne sont pas dans le paquet
  officiel** (les deux archives ont été vérifiées). Sans elles, on ne peut pas entraîner de modèle : c'est la priorité n°1.
- Soumission : fichier au format `y_test_zero.csv` (`id`, `valence_chunks_weighted_mean`,
  `arousal_chunks_weighted_mean`), mêmes ids et même ordre que `x_test_final.csv`.

**Protocole de validation.** Le split officiel train/test est aléatoire, stratifié par parlement et par année,
et **groupé par texte exact** ([audit §3](DATA_AUDIT.md#3-textes)). On le reproduit :

- 5 folds où toutes les copies d'un même texte restent dans le même fold (`hparis.cv.make_folds`,
  utilisé par `train.py`) ;
- un `KFold` classique fuiterait les 21,5 % de lignes dupliquées et surestimerait le score ;
- chaque score CV est aussi rapporté **par parlement** (la difficulté varie : interventions FR beaucoup plus courtes).

**Contraintes du règlement** (non négociables, disqualification de toute l'équipe) :

- ❌ aucun modèle pré-entraîné (BERT, sentence-transformers, word2vec/GloVe que nous téléchargerions) ;
  ✅ TF-IDF, embeddings ou réseaux **entraînés de zéro** sur nos textes ; ✅ colonnes fournies (`glove_mean_*`, `nrc_*`) ;
- ❌ AutoML (AutoGluon, H2O, auto-sklearn, FLAML, TPOT) ; Python uniquement ; ❌ API ou outil payant ; ❌ scraping ;
- ❌ ne jamais attribuer d'intentions ou d'opinions à une personne nommée à partir des prédictions ;
  ❌ ne pas tenter de reconstituer les cibles du test.

### Leviers identifiés par l'audit

1. **Texte brut** : TF-IDF mots (1-2 grammes) et caractères (3-5 grammes) + SVD, sur `clean_text`. Le dictionnaire
   décrit deux familles (E et I, 128 colonnes) calculées ainsi mais **non fournies** : on peut les recréer
   (elles ont été calculées sur une traduction anglaise que nous n'avons pas, donc on les calcule sur le texte d'origine).
2. **Mesures fournies** : un GBDT (LightGBM) sur les 214 colonnes est la baseline naturelle.
3. **Parlement et date** comme variables : les styles diffèrent fortement (médiane 11 mots au Sénat contre 69 aux Communes).
4. **Textes répétés** : 10 % des lignes train sont des formules répétées ≥ 100 fois (« Quel est l'avis du
   Gouvernement ? »). Les copies exactes ne passent jamais du train au test, mais **7,4 % des lignes test ont un
   quasi-doublon dans le train** (même texte à la casse/ponctuation près). Une feature « cible moyenne du texte
   normalisé » (calculée *out-of-fold*) peut aider.
5. **Modèles par langue** : FR et EN n'ont pas le même vocabulaire. Un modèle texte par langue, ou des features de
   langue, est à tester.

## 2. Données hors cible : `x_Italia`

- 438 394 interventions du parlement italien (2006 → 2022), mêmes 214 mesures, **sans `id`, `source` ni cible**,
  et **hors soumission**.
- Domaine très différent (AUC adversariale 1,00 contre le train) : appliquer un modèle FR/EN à l'italien est une
  **extrapolation**. À utiliser pour la tâche 2 (comparaison de parlements), avec les limites affichées.
- L'Allemagne est annoncée dans la présentation mais absente des fichiers.

## 3. Tâche 2 : innovation (pistes indicatives, aucune à déclarer)

| # | Piste | Ce que nos données permettent | Limites |
|---|---|---|---|
| 1 | Sur quels thèmes l'émotionalité augmente-t-elle, au-delà du thème lui-même ? | dictionnaire de 10 thèmes × 50 termes FR/EN/IT + `date` | le jeu « Vox Populi » cité n'est pas fourni |
| 2 | Comparer les parlements | `source`, Italia, familles B/H (lexique émotionnel), A/F (style) | Italia hors domaine ; périodes différentes selon les parlements |
| 3 | Émotionalité robuste et explicable | importances, SHAP, stabilité par parlement et par période | — |
| 4 | Émotion et théâtralité (interruptions, exclamations) | `native_applause_cue`, `native_laughter_cue`, `native_interruption_cue`, `exclamation_*` | signaux rares (> 99 % de zéros pour les indices d'applaudissements, de rires et d'interruptions) |
| 5 | Parlements et IA générative | comparer avant/après fin 2022 | pas de données UK après 2019 ; Assemblée jusqu'à 06/2024 seulement |

## 4. Livrables et échéances

⚠️ **Le règlement et la présentation ne donnent pas la même liste ni la même heure limite.**

| Source | Livrables | Heure limite |
|---|---|---|
| Règlement (Art. 7, 8) | code + prédictions ; document méthodologique (pdf/pptx/docx) ; maquette cliquable ; vidéo de 2:30 à 3:00 | dim. 29/11 **18:00** |
| Présentation + welcome doc | code + prédictions ; plateforme web (ex. github.io) ; article scientifique (2 p.) + livre blanc (1 p.) ; pitch de 3 min (12 finalistes) | dim. 29/11 **16:00** (rendu), puis audit du code de 16:00 à 17:00 |

→ **Retenir 16:00** tant que les organisateurs n'ont pas tranché. Le meilleur score du leaderboard est figé dimanche 16:00.

## 5. Définition du succès

| Volet | Critère |
|---|---|
| Leaderboard | métrique $\mathcal{L}$ sur le test ; garder un écart CV ↔ leaderboard faible et stable |
| Démarche scientifique | protocole de validation justifié (split groupé), limites et **biais** analysés (par parlement, par langue, traduction automatique, textes courts) |
| Innovation et pitch | une question de société claire, traitée avec les prédictions et les mesures fournies |

## 6. Questions à poser aux organisateurs

1. **Où sont les cibles d'entraînement (`y_train`) ?** Elles ne sont pas dans le paquet officiel.
2. Quelle est la **métrique** exacte ? Comment les deux cibles sont-elles agrégées ? Y a-t-il une limite de
   soumissions et un leaderboard public/privé ?
3. Quelle est l'**échelle** des cibles ? Comment le score par *chunk* et sa pondération sont-ils définis ?
4. Quelle est la **liste officielle des livrables** et l'**heure limite** (16:00 ou 18:00) ?
5. Les données **Allemagne** et le jeu **Vox Populi** vont-ils être fournis ?
6. La traduction anglaise (`text_en`) qui a servi aux familles B, D, G et H peut-elle être fournie ?
7. Un outil de réglage d'hyperparamètres comme Optuna est-il autorisé (ce n'est pas de l'AutoML) ?
