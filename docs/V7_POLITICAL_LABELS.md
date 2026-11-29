# Étiquettes humaines sur discours politique : validation et entraînement (`hparis.polit_labels`)

## Objectif

Nos professeurs anglais (TF-IDF EmoBank, `DualAxisNeuralModel`) sont appris sur EmoBank (phrases
non politiques). On mesure ici leur validité **dans le domaine** sur deux corpus politiques annotés
par des humains, puis on ajoute ces étiquettes à l’entraînement du professeur neuronal, avec un
poids de domaine réglé par validation croisée. Aucun modèle pré-entraîné ; aucune soumission ni score
de leaderboard.

## Sources, licences, citations

Téléchargées une fois dans `data/external/<nom>/` (non versionné), chacune avec un `LICENCE_NOTE.txt`.
Seuls des CSV (et README) ont été extraits ; aucun script des archives n’a été exécuté.

| Dossier | Source | Taille | Licence | Contenu utilisé |
|---|---|---|---|---|
| `cochrane_emotion/` | https://github.com/ccochrane/emotionTranscripts (zip de `master`, commit `a96fd03`) | 196 Mo (zip conservé) | aucune licence explicite : données de réplication, usage de recherche, citées, non redistribuées | `textCoderAverages.csv`, `cm_coding2.csv`, `hansardExtractedVideoTranscripts.csv` |
| `gennaro_ash/` | https://zenodo.org/records/5748084 (`replication_material.zip`) | 2,13 Go téléchargés, 4 Mo conservés (archive supprimée après extraction) | CC BY 4.0 | `validation_round1.csv`, `validation_round2.csv` (+ `validation_consolidated.csv`, sous-ensemble) |

- Cochrane, C., Rheault, L., Godbout, J.-F., Whyte, T., Wong, M. W.-C., & Borwein, S. (2022).
  The Automatic Analysis of Emotion in Political Speech Based on Transcripts. *Political
  Communication*, 39(1), 98-121. https://doi.org/10.1080/10584609.2021.1952497
- Gennaro, G., & Ash, E. (2022). Emotion and Reason in Political Language. *The Economic Journal*,
  132(643), 1037-1059. https://doi.org/10.1093/ej/ueab104

## Construction des étiquettes

- **Cochrane (Chambre des communes du Canada, anglais)** : 1 020 phrases de la période des questions
  (~23 mots), 413 orateurs. Trois codeurs « texte » ont noté deux fois chaque phrase (0-10) ;
  `V_raw` = moyenne des trois codeurs de leur moyenne sur deux tours pour *sentiment*, `A_raw` idem
  pour *activation* (NaN ignorés). Texte = `englishHansard`, exactement ce que les codeurs ont lu.
  Corrélation V/A humaine : -0,686. Pour l’entraînement, mise à l’échelle min-max sur la plage
  observée vers 1-5 (échelle EmoBank), recalculée sur les seuls plis d’entraînement en CV.
- **Gennaro-Ash (Congrès des États-Unis)** : jugements par paires de travailleurs MTurk. Chaque paire
  oppose la phrase « émotionnelle » A et la phrase « cognitive » B des auteurs ; deux questions
  (laquelle est plus émotionnelle, laquelle est plus cognitive). Sur l’axe émotion-raison, les deux
  réponses sont des comparaisons : A gagne si elle est jugée plus émotionnelle, ou si B est jugée
  plus cognitive. Tours 1 et 2 réunis, travailleurs ayant échoué un test d’attention et réponses
  vides exclus : **5 346 jugements, 1 716 paires, 3 368 phrases**. Score latent par phrase par un
  modèle de **Bradley-Terry** codé de zéro (itérations MM de Hunter 2004, lissage bayésien d’une
  victoire et d’une défaite virtuelles contre une référence de force 1) → `A_raw` (étiquette de type
  arousal). Les paires étant disjointes, ce score est surtout un contraste intra-paire ; on rapporte
  donc aussi la **précision par paire** (part des jugements où le modèle classe le gagnant humain
  plus haut). Accord moyen des jugements avec la majorité de leur paire : 0,94.
  Pour l’entraînement, standardisation sur la moyenne et l’écart-type de l’arousal EmoBank.

## A. Validation dans le domaine (aucun réentraînement)

`python -m hparis.polit_labels --out reports/v7_polit_validation.json validate`

| Professeur | Cochrane V (Pearson / Spearman) | Cochrane A (Pearson / Spearman) | Gennaro-Ash BT (Pearson / Spearman) | Gennaro-Ash précision par paire |
|---|---|---|---|---|
| TF-IDF EmoBank (`fit_text_model(use_semeval=False)`) | 0,5086 / 0,5017 | 0,1881 / 0,1748 | 0,5173 / 0,5129 | 0,7875 |
| `DualAxisNeuralModel` (`emobank_neural.joblib`) | **0,6158 / 0,6181** | **0,2850 / 0,2648** | **0,5938 / 0,5881** | **0,8217** |

Le professeur neuronal domine sur les trois mesures. La valence se transfère bien au discours
parlementaire ; l’activation de Cochrane reste faible, ce que les auteurs observent aussi (le texte
capte le sentiment, mal l’activation).

## B. Entraînement avec les nouvelles étiquettes

`python -m hparis.polit_labels --out reports/v7_polit_training.json train`

- Seul le membre « concat TF-IDF + SIF + Ridge » (poids 0,85 du mélange) est réajusté, sur EmoBank
  train+dev (+ SemEval V-reg pour V, comme le modèle de base) + éléments politiques avec un poids
  d’échantillon ; le membre MLP (0,15) est conservé. Avec un poids nul, le modèle de base est
  reproduit exactement.
- Poids de Cochrane réglé par **CV à 5 plis groupés par orateur** (`GroupKFold`, SEED 42) ; critère :
  Spearman moyen par pli, sous contrainte **baisse de Pearson EmoBank test ≤ 0,01** (modèle réajusté
  sur tout Cochrane). Puis, pour A, poids de Gennaro-Ash réglé de la même façon (Cochrane A fixé).

Grille Cochrane, valence (CV Cochrane / EmoBank test V Pearson, base 0,6067) :

| Poids | 0 | 0,05 | 0,1 | 0,2 | **0,3** | 0,5 | 1 |
|---|---|---|---|---|---|---|---|
| Spearman moyen par pli | 0,6209 | 0,6737 | 0,6976 | 0,7181 | **0,7264** | 0,7376 | 0,7471 |
| EmoBank test V | 0,6067 | 0,6066 | 0,6056 | 0,6031 | **0,6002** | 0,5945 ✗ | 0,5822 ✗ |

Grille Cochrane, arousal (EmoBank test A Pearson, base 0,3795) :

| Poids | 0 | **0,05** | 0,1 | 0,2 | 0,3 | 0,5 | 1 |
|---|---|---|---|---|---|---|---|
| Spearman moyen par pli | 0,2660 | **0,3372** | 0,3430 | 0,3501 | 0,3606 | 0,3792 | 0,4132 |
| EmoBank test A | 0,3795 | **0,3750** | 0,3692 ✗ | 0,3584 ✗ | 0,3496 ✗ | 0,3364 ✗ | 0,3155 ✗ |

Grille Gennaro-Ash, arousal (Cochrane A à 0,05 ; grille étendue à 4 et 8 dans
`reports/v7_polit_training_ga_ext.json`) :

| Poids GA | 0 | 0,25 | 0,5 | 1 | **2** | 4 | 8 |
|---|---|---|---|---|---|---|---|
| Spearman moyen par pli (Cochrane A) | 0,3372 | 0,3614 | 0,3694 | 0,3776 | **0,3822** | 0,3786 | 0,3725 |
| EmoBank test A | 0,3750 | 0,3775 | 0,3770 | 0,3755 | **0,3722** | 0,3666 | 0,3594 |

Bilan (base = `emobank_neural.joblib`, retenu = `emobank_neural_polit.joblib`) :

| Mesure | Base | Retenu (Cochrane V 0,3 ; A 0,05 + GA 2) |
|---|---|---|
| Cochrane V, CV par orateur, Spearman moyen ± é.-t. | 0,6209 ± 0,0371 | **0,7264 ± 0,0257** |
| Cochrane V, CV, Pearson / Spearman hors-pli poolés | 0,6158 / 0,6181 | **0,7239 / 0,7312** |
| Cochrane A, CV par orateur, Spearman moyen ± é.-t. | 0,2660 ± 0,0582 | **0,3822 ± 0,0553** |
| Cochrane A, CV, Pearson / Spearman hors-pli poolés | 0,2850 / 0,2648 | **0,3772 / 0,3575** |
| Gennaro-Ash, CV par paire, précision par paire | 0,8124 | **0,8515** |
| Gennaro-Ash, CV par paire, Pearson / Spearman BT | 0,5706 / 0,5628 | **0,7149 / 0,6890** |
| EmoBank test V, Pearson / Spearman | 0,6067 / 0,6107 | 0,6002 / 0,6077 (-0,0065) |
| EmoBank test A, Pearson / Spearman | 0,3795 / 0,3278 | 0,3722 / 0,3304 (-0,0073) |
| ParlaSent EN 3 niveaux, Pearson / Spearman | 0,5323 / 0,5385 | 0,5285 / 0,5360 |
| ParlaSent EN 6 niveaux, Pearson / Spearman | 0,6099 / 0,6206 | 0,6036 / 0,6119 |

(La ligne Gennaro-Ash « base » utilise déjà Cochrane A à 0,05 dans le modèle, sans GA.)

## Modèle retenu

`models/emobank_neural_polit.joblib` : `{"model": DualAxisNeuralModel, "report": ...}`, autonome
(plongements PPMI+SVD inclus, aucune dépendance à `data/external` à l’inférence), même interface
`predict(texts) -> (n, 2)` sur `[0, 1]`. Inférence sur 10 000 discours de `sample_x_test` découpés en
phrases : **18,0 s**, 0 NaN, sorties dans `[0,349 ; 0,612]`
(`python -m hparis.polit_labels benchmark --nrows 10000`).

## Limites

1. Petits corpus (1 020 phrases canadiennes ; paires Gennaro-Ash disjointes) : gains réels mais à
   interpréter avec les écarts-types par pli.
2. Le gain sur Cochrane se paie d’une légère baisse sur EmoBank et ParlaSent (≤ 0,01 en Pearson) : on
   spécialise le professeur vers le discours parlementaire anglais, pas vers le français.
3. Échelles : min-max sur Cochrane (variance plus forte qu’EmoBank, d’où des poids optimaux faibles) ;
   l’activation lue sur transcription reste une cible bruitée (Cochrane et al. 2022).
4. Le score Bradley-Terry est surtout intra-paire ; la précision par paire est la mesure la plus fiable.
