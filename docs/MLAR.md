# MLAR-0 : modèle latent multi-vues (version minimale)

*28/11 · code : [src/hparis/mlar.py](../src/hparis/mlar.py), [scripts/mlar0.py](../scripts/mlar0.py) (`make mlar0`) ·
diagnostics : [reports/mlar0_diagnostics.md](../reports/mlar0_diagnostics.md). Prérequis : `make preprocess`,
`make submissions3`.*

## 1. L'idée, et ce que l'analyse critique a retenu

**MLAR** (Multi-View Latent Affect Regression, nom donné pour ce projet) suppose un ton émotionnel latent $z_i$ par
intervention. Plusieurs estimateurs imparfaits (« vues ») en donnent chacun une mesure, et on estime sans étiquette
combien se fier à chacun.

**Ce que disent les articles de référence**
- **Tenzer et al. 2022 (U-PCR).** Le modèle est $f_i(x) = \mathbb E[Y|X] + h_i(x)$. Il suppose des experts **précis, sur
  l'échelle de Y**, des corrélations d'erreurs **rares** (au moins 5 experts, moins de $(m-1)/2$ paires corrélées), et
  surtout **une moyenne de Y connue et une borne sur sa variance**. Aucune de ces hypothèses ne tient chez nous : vues
  faibles, familles d'erreurs corrélées, échelle de la cible inconnue. **Non applicable tel quel.**
- **Rheault et al. 2016.** Embeddings entraînés **de zéro** sur le Hansard, **200 mots-graines choisis à la main**
  (sans termes de domaine), et un score de mot fondé sur la proximité aux graines. C'est la source de la vue F2 ci-dessous.
- **Optimum du CCC** (dérivation de l'équipe ; l'article *On Optimal Correlation-Based Prediction* n'était pas
  accessible). Pour toute fonction $f(X)$, $\mathrm{corr}(f, Y) \le \sigma_g/\sigma_Y$ avec $g = \mathbb E[Y|X]$. Le meilleur
  prédicteur pour le CCC est donc $\mu_Y + \sigma_Y (g - \mu_g)/\sigma_g$ : d'abord classer, ensuite calibrer.
- **Modèles pré-entraînés** (transformers multilingues, classifieurs d'émotions) : **interdits** (Art. 7), donc écartés.

**Vues retenues ou écartées**

| Vue | Statut |
|---|---|
| NRC, TextLex | ✅ famille F1 |
| Lexique de domaine à graines | ✅ famille F2 (dans l'espace GloVe fourni) |
| Marqueurs linguistiques | ✅ famille F3, faible |
| Lexiques externes (NRC mot à mot, FAN) | ⚠️ zone grise, non utilisés |
| Modèle contextuel, classifieur d'émotions | ❌ pré-entraînés |

**Décision du 28/11 : les colonnes GloVe fournies sont autorisées** (`hparis.columns`). Ce sont des colonnes calculées et
fournies par les organisateurs ; nous n'exécutons nous-mêmes aucun modèle pré-entraîné.

## 2. Identifiabilité : pourquoi 3 familles

Modèle par axe et par langue : $p_{ij} = \alpha_j + \beta_j z_i + \gamma_j h_{i,g(j)} + \varepsilon_{ij}$, avec un facteur
$h$ propre à chaque famille. Seules les corrélations **entre familles différentes** identifient les saturations :
$\mathrm{corr}(F_j, F_k) = \beta_j \beta_k$. Avec 3 familles (méthode des triades) :

$$
\beta_1 = \sqrt{\frac{r_{12}\,r_{13}}{r_{23}}}, \qquad w_j \propto \frac{\beta_j}{1-\beta_j^2}
$$

- Il faut **au moins 3 familles** aux erreurs indépendantes, et des corrélations **toutes positives**. Sinon, pas de facteur
  identifiable, et on garde F1 seul.
- Les saturations sont plafonnées à 0,95, pour qu'aucun poids ne devienne infini.
- Les corrélations sont calculées sur des rangs, **effet de la longueur retiré**. Sans ça, les colonnes souvent nulles
  semblent corrélées simplement parce que les textes longs en contiennent plus (piège rencontré lors du premier essai de
  variables latentes).

**Limite fondamentale.** $z$ est ce que les vues **ont en commun**, pas la cible. Si elles partagent un biais (thème,
longueur), le modèle le renforce. MLAR maximise le consensus ; que le consensus soit la cible reste une hypothèse.

## 3. Les trois familles de MLAR-0

| Famille | Vue | Professeur | Erreurs indépendantes de F1 ? |
|---|---|---|---|
| **F1** lexicale | `textlex` (lexique appris, [LEXIQUE_APPRIS.md](LEXIQUE_APPRIS.md)) | NRC | — |
| **F2** distributionnelle | projection des moyennes GloVe (longueur retirée) sur un **axe défini par des graines** | aucun | oui, sauf thème commun |
| **F3** marqueurs | valence : cadrage + posture ; arousal : ponctuation + intensifieurs (rangs moyens) | aucun | oui |

**Les graines** (`hparis.mlar.SEEDS`) : 18 à 21 mots par langue, par axe et par pôle. Ce sont des mots émotionnels
généraux (*good, terrible, calm, outrage* ; *excellent, honte, calme, scandale*), sans terme parlementaire ni nom propre,
choisis pour ce projet. Ils ne viennent d'aucun lexique externe.

- **Valence** : **une seule direction**, estimée sur les discours anglais. GloVe est calculé sur la traduction anglaise
  pour tous les discours, et les directions anglaise et française concordent (cosinus 0,70). La direction anglaise
  appliquée au français fait même un peu mieux que la française.
- **Arousal** : **une direction par langue**. La direction anglaise appliquée au français donne une corrélation
  **négative** avec l'arousal NRC (−0,19). L'axe d'arousal est donc instable, et capte probablement en partie du thème.

**Exploration (train)**
- Axe de valence anglais : corrélation de 0,43 avec NRC, et de **0,40 avec textlex sur les discours sans aucune
  graine**. Il capte donc un vrai sens, pas seulement la présence des mots choisis.
- En français : 0,26 avec NRC. Arousal : 0,13 (EN) et 0,27 (FR).
- Une régression GloVe → NRC reproduit NRC à 0,37 – 0,77 seulement (textlex : 0,75 – 0,94). Ce sont donc des
  informations nettement différentes.

## 4. Combinaison et calibration

- Les poids sont estimés **sur le train** et appliqués au test (`fit_weights`, `combine`).
- Dans chaque langue, la combinaison est **ramenée à la moyenne et à l'écart-type de textlex** : la structure entre
  langues du lexique appris est conservée.
- La calibration finale est **identique à celle de la soumission textlex** : moyenne et écart-type de NRC brut sur les
  discours du test qui ont des mots NRC.

**Analyse de sensibilité de la calibration** (sans leaderboard). $C_b = 2r/(1+r^2)$ dépend de $\log r$ de façon
symétrique, avec $r = \sigma_{\hat y}/\sigma_Y$. Si $\sigma_Y$ est dans un intervalle plausible $[a, b]$, le choix qui
minimise la perte maximale est $\hat\sigma = \sqrt{ab}$. Pour $[0{,}03 ; 0{,}15]$, on trouve 0,067, proche de notre 0,074 :
la calibration actuelle est presque minimax pour l'écart-type (perte maximale × 0,75). La moyenne reste le risque principal
(un décalage d'un écart-type coûte × 0,67).

## 5. Résultats

Voir [reports/mlar0_diagnostics.md](../reports/mlar0_diagnostics.md) pour les tableaux complets.

Exécution du 28/11 (1 min 30, 5,4 Go de RAM). Poids estimés sur le train, intervalles sur 30 tirages bootstrap de
150 000 discours :

| Axe | Langue | Corr. entre familles F1-F2 / F1-F3 / F2-F3 | Poids F1 / F2 / F3 | Corr. avec textlex (test) |
|---|---|---|---|---|
| Valence | EN | 0,46 / 0,29 / 0,14 | **0,91** / 0,06 / 0,03 (stable) | 0,998 |
| Valence | FR | 0,19 / 0,24 / 0,09 | 0,69 / 0,14 / 0,18 (stable) | 0,950 |
| Arousal | EN | 0,19 / 0,10 / **−0,02** | pas de facteur : textlex seul | 1,000 |
| Arousal | FR | 0,35 / 0,06 / 0,10 | 0,24 / **0,70** / 0,06 (stable) | **0,552** |

**Lecture**
- **Valence** : le facteur revient à textlex en anglais (91 % du poids). En français, l'axe GloVe et les marqueurs
  apportent une correction modérée (31 % du poids). Les poids sont stables entre tirages et cohérents entre parlements
  (F1 pèse 0,61 à 0,91).
- **Arousal français** : le facteur repose surtout sur l'axe GloVe (saturation 0,76 contre 0,47 pour textlex). Mais
  cette estimation dépend de **deux petites corrélations** (F1-F3 = 0,06, F2-F3 = 0,10). Un faible biais commun entre F2
  et F3, par exemple un thème, suffirait à la gonfler. Le bootstrap ne mesure que le bruit d'échantillonnage, pas ce
  risque. Résultat cohérent à l'Assemblée et au Sénat (poids F2 de 0,62 et 0,70), différent aux Communes.
- **Arousal anglais** : aucune structure commune (F2-F3 négatif ; idem au Congrès).
- **Fichier candidat** `submissions/mlar0_20261128_1404.csv` : mêmes moyenne et écart-type que textlex. Corrélation avec
  textlex : 0,96 en valence, 0,66 en arousal (tous discours confondus).

## 6. Ce que la soumission testera

Le leaderboard donne un CCC par axe. À calibration égale avec `textlex` :
- **valence** : presque inchangée, puisque F1 domine. Un écart viendrait surtout du français ;
- **arousal** : change surtout en français (arousal anglais = textlex, faute de facteur identifiable). **La soumission teste
  donc essentiellement l'hypothèse « l'axe GloVe d'arousal français apporte de l'émotion, pas seulement du thème ».**

## Limites

- Le facteur mesure le consensus des vues, pas la cible.
- Les graines sont un choix heuristique. Une autre liste donnerait un autre axe, surtout pour l'arousal (instable).
- F3 est faible (saturations de 0,1 à 0,3) et repose sur des colonnes souvent nulles.
- Sans annotation humaine, aucune validation dans le bon domaine : seul le leaderboard tranche.

## 7. Échelle par langue (candidat `rel`, `make rel`)

**Constat (sans étiquette).** Le CCC est calculé sur tout le test, donc la dispersion donnée à chaque langue compte.
Avec un Ridge par langue, textlex donne au français un écart-type **2 à 2,5 fois** celui de l'anglais (valence :
0,090 / 0,095 contre 0,038 / 0,054), alors que le français est la langue la moins fiable (interventions très courtes,
saturation sur le facteur 0,71 contre 0,95). Le bruit français pèse donc trop dans la corrélation globale. En arousal,
2 % des lignes (formules de procédure d'une ligne) portent 49 % de la variance.

**Principe.** Si un score $z_g$ a une corrélation $r_g$ avec la cible dans le groupe $g$, la meilleure prédiction
globale est $\mu_g + r_g\,\sigma_Y\,z_g$ : plus un groupe est bruité, plus sa dispersion doit être faible. Avec des
écarts-types de cible égaux entre langues et $r_g \propto$ la saturation de textlex sur le facteur MLAR-0, le calcul
donne un ρ global multiplié par environ **1,12** en valence (0,746 c → 0,839 c, où c = corr(facteur, cible)).
Ce gain est une estimation, pas une mesure.

**Transformation** (par langue, puis calibration globale inchangée) : écrêtage à médiane ± 4 écarts-types robustes
(1,4826 × MAD), écart-type ∝ saturation (valence EN 0,95, FR 0,71), moyenne de la langue conservée.

**Le candidat teste une idée par axe**, puisque le leaderboard note les deux axes séparément :
- **valence** = textlex remis à l'échelle (corr 0,88 avec textlex). Hypothèse : *réduire la dispersion du français
  améliore ρ* ;
- **arousal** = MLAR-0 tel quel (corr 0,66 avec textlex). Hypothèse : *l'axe GloVe d'arousal français apporte de
  l'émotion* (section 6).

**Risque.** Si la cible a vraiment une dispersion bien plus forte en français (par exemple parce que les textes
courts reçoivent des scores extrêmes), la remise à l'échelle fait baisser la valence. Le résultat du leaderboard le dira.
