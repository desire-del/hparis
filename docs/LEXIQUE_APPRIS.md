# Lexique appris et expérience des 3 soumissions

*28/11 · code : [src/hparis/textlex.py](../src/hparis/textlex.py), [src/hparis/evaluate.py](../src/hparis/evaluate.py),
[scripts/make_submissions.py](../scripts/make_submissions.py). Prérequis : `make preprocess`
([PREPROCESSING.md](PREPROCESSING.md)).*

## En bref

- La métrique est le **CCC de Lin** : elle récompense le bon **classement** des discours, mais aussi la bonne
  **moyenne** et la bonne **dispersion**.
- On ne connaît ni les cibles ni leur échelle. On construit donc des scores **sans étiquettes**, et seul le
  leaderboard dit lequel ressemble le plus à la cible.
- Ce document décrit un nouveau score, le **lexique appris** sur nos propres discours, et une expérience de
  **3 soumissions calibrées de la même façon** pour savoir à quel type de cible on a affaire.

## 1. Ce que le CCC change

$$
\text{CCC} = \rho \times C_b, \qquad C_b = \frac{2}{v + 1/v + u^2}, \quad v = \frac{\sigma_{\hat y}}{\sigma_y}, \quad u = \frac{\mu_{\hat y} - \mu_y}{\sqrt{\sigma_y\sigma_{\hat y}}}
$$

| Erreur de calibration | Facteur sur le score |
|---|---|
| dispersion 1,4 fois trop petite ou trop grande | × 0,94 |
| dispersion 2 fois trop petite ou trop grande | × 0,80 |
| moyenne décalée de 1 écart-type de la cible | × 0,67 |

- Un score débruité (shrinkage) est trop **resserré** : il faut ensuite lui rendre la bonne dispersion.
- Pour comparer des méthodes entre elles, on leur donne **la même moyenne et le même écart-type**
  (`evaluate.calibrate`). L'écart de CCC au leaderboard reflète alors seulement le classement (ρ).
- `evaluate.ccc_parts` donne la décomposition (ρ, v, u) pour voir ce qui limite un score.

## 2. Pourquoi pas un modèle à variables latentes (essai écarté)

On a d'abord testé un modèle factoriel combinant plusieurs **méthodes** de mesure de la valence : le lexique NRC,
le vocabulaire de cadrage, la posture (remerciements, coopération, confrontation) et les négations.

- Un modèle naïf annonçait un gain énorme, mais c'était un **artefact**. Le cadrage était compté deux fois (texte
  d'origine et traduction, même liste de mots), et ces colonnes valent presque toujours 0, ce qui reflète la longueur
  des textes.
- Une fois corrigé, **NRC porte presque toute l'information commune** (corrélation de 0,17 à 0,30 avec chaque autre
  méthode, contre 0,05 à 0,12 entre les autres). Le gain n'est que de **+2 à +3 %** de corrélation avec le facteur
  pour la valence, et il est **nul pour l'arousal** (ponctuation et emphase non corrélées à l'arousal NRC).

Conclusion : les colonnes fournies hors NRC apportent très peu d'information émotionnelle indépendante. Pour faire
mieux, il faut **retourner au texte**.

## 3. Le lexique appris

**Idée.** Apprendre, sur nos 1,24 million de discours, la valeur émotionnelle de chaque mot ou paire de mots, à partir
des moyennes NRC fournies. On n'utilise ni étiquette, ni ressource pré-entraînée.

**Méthode** (`textlex.cross_fit_predict`), un modèle par langue :
1. TF-IDF de mots et de paires de mots sur le **texte d'origine** (français pour l'Assemblée et le Sénat).
2. Régression Ridge de la moyenne NRC du discours (`nrc_V_mean`, `nrc_A_mean`).
3. Chaque discours est pondéré par sa **fiabilité** n / (n + k) : un discours avec 2 mots NRC compte peu, un
   discours avec 100 mots compte beaucoup (k vient du shrinkage de `hparis.lexicon`).
4. Les discours sans aucun mot NRC ne servent pas à l'entraînement (leur 0,5 est une valeur par défaut), mais ils
   reçoivent un score calculé à partir de leurs mots.
5. **Les noms propres probables sont retirés du vocabulaire** : les mots écrits avec une majuscule dans au moins 90 %
   de leurs occurrences. Le modèle ne doit pas associer une émotion à une personne (règlement, Art. 7 bis).
6. **Prédiction croisée** : chaque discours est noté par un modèle qui ne l'a pas vu (3 folds groupés par texte
   exact). Train et test sont utilisés ensemble, puisque les colonnes NRC existent pour les deux et qu'aucune cible
   n'intervient.

**Résultats de l'exploration** (train, hors échantillon) : corrélation entre le lexique appris et la moyenne NRC.

| Mots NRC reconnus | Anglais | Français (texte d'origine) |
|---|---|---|
| 1-2 | 0,78 – 0,80 | 0,76 – 0,83 |
| 31-100 | 0,92 – 0,93 | 0,78 – 0,81 |
| plus de 100 | 0,93 – 0,95 | 0,80 – 0,82 |

- En anglais, le modèle a pratiquement **reconstitué le lexique NRC mot à mot** à partir des seules moyennes, et il
  l'étend aux mots associés par le contexte.
- En français, il retrouve une valeur calculée sur une traduction qu'on n'a pas, à partir du texte d'origine.
- Les mots les plus influents ont du sens : *remercie, excellent, sagesse, thank, agree* d'un côté ; *scandaleux,
  honte, wrong, crime, war* de l'autre.

**Essai écarté : la combinaison de Fay-Herriot.** On a voulu rapprocher la moyenne NRC du lexique appris, au lieu de
la moyenne du parlement. Mais le lexique lit **les mêmes mots** que NRC, donc leurs erreurs ne sont pas indépendantes.
Le modèle se reporte alors entièrement sur le lexique (k' = 120 à 750 mots).

## 4. L'expérience des 3 soumissions

`make submissions3` écrit trois fichiers dans `submissions/` (ignoré par git), **calibrés de la même façon** : même
moyenne et même écart-type que la moyenne NRC brute sur les discours du test qui ont des mots NRC.

| Fichier | Score | Si c'est le meilleur, la cible ressemble probablement à… | Suite logique |
|---|---|---|---|
| `nrc_raw_*.csv` | moyenne NRC telle que fournie | une moyenne lexicale de type NRC sur la traduction | coller au lexique exact, imiter les chunks |
| `shrink_*.csv` | shrinkage vers la moyenne du parlement | un ton « latent », très structuré par parlement | débruiter davantage, travailler la calibration par parlement |
| `textlex_*.csv` | lexique appris (texte d'origine) | un score plus lisse et contextuel (par ex. un modèle sur des chunks) | enrichir le modèle texte, combiner avec NRC |

**Règles de l'expérience**
- Soumettre les 3 fichiers **sans les modifier**, et noter les 3 CCC dans [reports/experiments.md](../reports/experiments.md).
- C'est une comparaison de 3 méthodes différentes. On ne s'en sert pas pour déduire la moyenne ou l'écart-type de la
  cible (Art. 7 bis v).
- Si les écarts entre les 3 sont faibles, le classement compte peu face à la calibration : il faudra alors obtenir
  l'échelle des cibles auprès des organisateurs.

## Ce que montre l'analyse des 3 fichiers

Notebook : [notebooks/04_nlp/ds_textlex_analysis.ipynb](../notebooks/04_nlp/ds_textlex_analysis.ipynb) (lot du 28/11, test).

- **Discours courts.** Le lexique appris ne les lisse pas : sur les discours de 0 à 2 mots NRC, il est aussi dispersé
  que NRC brut (écart-type d'environ 0,17 en valence, une fois calibré). Il leur donne des scores aussi marqués,
  calculés à partir de leurs mots. Seul le shrinkage les resserre.
- **Formules répétées** (7,7 % du test). NRC brut et le lexique appris leur donnent des scores extrêmes (valence
  moyenne 0,60 et 0,65, écart-type environ 0,17), le shrinkage non (0,56). Leur traitement pèsera dans le résultat.
- **Shrinkage et parlements.** Très resserré à l'intérieur de chaque parlement, le shrinkage est fortement étiré par la
  calibration globale, ce qui **amplifie les écarts entre parlements** (valence moyenne de 0,53 au Sénat contre 0,60 au
  Congrès, au lieu de 0,55 à 0,58 pour NRC brut). Il donne aussi deux scores différents à une même formule selon le
  parlement : 13,6 % des groupes de copies du test, contre 0,5 % pour NRC brut et 0,01 % pour le lexique appris. Son score
  au leaderboard mesurera donc surtout si la cible a de tels écarts entre parlements.

## Limites

- Le lexique appris **apprend aussi des mots thématiques** : *opposition*, *tax* (valence basse), *nucléaire*,
  *président* (arousal haut). Ils reflètent les sujets associés à des mots émotionnels, pas une émotion. À signaler dans
  le dossier de méthodologie, en particulier pour *opposition* (risque de biais politique).
- Le lexique appris **hérite des biais de NRC**. Par exemple, des termes de procédure (« défendu », « défavorable »,
  « retiré ») sont classés négatifs : c'est l'avis de NRC sur leur traduction, pas forcément une émotion.
- Le filtre des noms est une heuristique. Il retire aussi des mots institutionnels écrits avec une majuscule
  (« Gouvernement »), et peut laisser passer un nom souvent écrit en minuscules.
- La calibration commune (moyenne et écart-type de NRC brut) est une **hypothèse** : l'échelle réelle de la cible est
  inconnue.
- Italia n'est pas concerné : pas de modèle italien, et Italia est hors soumission.
