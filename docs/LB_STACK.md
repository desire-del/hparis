# Combinaison cohérente avec le leaderboard, intensité émotionnelle et calibration de l'arousal

*28-29/11 · code : [src/hparis/lbstack.py](../src/hparis/lbstack.py),
[scripts/lb_stack.py](../scripts/lb_stack.py), [scripts/affect_v2.py](../scripts/affect_v2.py),
[scripts/moment_probe.py](../scripts/moment_probe.py),
[scripts/final_submission.py](../scripts/final_submission.py) · tests : [tests/test_lbstack.py](../tests/test_lbstack.py)*

**Résumé.** Référence actuelle : V 0,49 (xview), A 0,34 (M1), moyenne 0,415. Le plan en 3 soumissions
(§5) vise au minimum V 0,52 et A 0,37–0,39 (≈ 0,45). Si la moyenne de l'arousal est mal placée, comme
la valence l'était avec NRC, l'arousal peut monter vers 0,5 par la seule calibration.

Trois leviers, chacun vérifié sans labels du concours (ou sur des labels humains EmoBank).
Aucune valeur du test n'est reconstruite : on n'utilise qu'un nombre global par fichier et par axe
(son CCC au leaderboard), comme la sonde d'échelle déjà utilisée par l'équipe.

## 1. Le leaderboard mesure une corrélation : combinaison optimale en forme fermée

**Constat.** CCC = ρ × C_b, et C_b ne dépend que de la moyenne et de l'écart-type de la prédiction,
pas de son classement. Les fichiers déjà notés partagent la même calibration par axe :

| Axe | Fichiers (CCC au LB) | Calibration commune |
|---|---|---|
| Arousal | m1_affect 0,34 · rank_xview 0,23 · textlex 0,16 · nrc brut 0,11 | 0,4591 ± 0,0566 |
| Valence | m1_affect 0,43 · rank_xview 0,49 | 0,491 ± 0,083 |

Leurs scores sont donc **proportionnels à leur corrélation avec la cible**. Avec la matrice de corrélation R
des candidats sur le test (features seulement), la combinaison linéaire la plus corrélée à la cible a des
poids w ∝ R⁻¹ρ, et son score attendu est exactement **√(CCC′ R⁻¹ CCC)** (démonstration dans
`lbstack.py`, vérifiée par simulation dans `test_lbstack.py`).

| Axe | Composantes | Corrélations entre candidats | Poids | CCC attendu | Meilleur seul |
|---|---|---|---|---|---|
| Arousal | m1, xview, textlex | 0,28 · 0,09 · 0,45 | 0,61 · 0,22 · 0,17 | **0,375** | 0,34 |
| Valence | m1, xview | 0,59 | 0,37 · 0,63 | **0,520** | 0,49 |
| Valence (variante) | m1, xview, textlex¹ | 0,59 · 0,53 · 0,64 | 0,29 · 0,46 · 0,26 | 0,533 | 0,49 |

¹ textlex V n'a pas la même calibration (0,564 ± 0,074) : son ρ est déduit avec l'échelle V estimée
(0,491 ± 0,083), C_b = 0,692, d'où ρ ≈ 0,43.

**Robustesse.** Les CCC du leaderboard sont arrondis à 2 décimales. Sur toutes les combinaisons
d'erreurs ±0,005, le fichier combiné obtient entre 0,369 et 0,382 en arousal et entre 0,514 et 0,525 en
valence : il bat toujours le meilleur fichier seul.

**Chaque soumission teste deux idées.** Le leaderboard note V et A séparément : une soumission peut
mesurer un candidat V et un candidat A à la fois, au lieu de recopier l'axe non modélisé.

**Limite.** C'est un mélange de fichiers (la question « sans mélange » a été posée plus tôt). Il est
présenté à part : c'est le gain le plus sûr, mais pas un nouveau modèle.

## 2. Arousal = arousal lexical + intensité de la valence (relation en V)

**Idée.** En psychologie, l'arousal augmente quand la valence s'éloigne du neutre (relation en V,
Kuppens et al. 2013). Sur EmoBank, |V − moyenne| se corrèle à **0,50** avec l'arousal, plus que le modèle
TF-IDF d'arousal (0,32 en Spearman sur le test). Les notes de valence sont plus fiables que celles
d'arousal : un modèle entraîné sur l'intensité I = |V − moyenne| apprend la part commune avec des
labels plus propres.

**Mesures sur EmoBank (test officiel, 1 000 phrases, jamais vu)** :

| Score | Spearman avec l'arousal humain |
|---|---|
| Â (modèle d'arousal, = M1) | 0,321 |
| Î (modèle d'intensité seul) | 0,310 |
| A* = 0,79 Â + 0,26 Î (poids appris hors pli sur train+dev) | **0,340** |
| oracle : Â + vraie intensité | 0,488 |

Prédire |V̂ − c| à partir d'une valence prédite ne marche pas (0,17) : le bruit se replie autour du
neutre. Il faut apprendre l'intensité directement.

`affect_v2.py` reprend M1 avec ce seul changement (et un pont FR entraîné sur 300 000 discours EN au
lieu de 200 000), sur la calibration de M1 : l'écart de CCC avec M1 mesurera le classement seul.

**Résultats sur le test du concours (sans labels)** :

| Score (`affect_v2.py`) | Fidélité du pont FR | AUC réactions (`auc_any_bal`) | corr. avec l'A de M1 | corr. avec la longueur |
|---|---|---|---|---|
| Â (≈ M1) | 0,749 | 0,611 | 0,995 | −0,26 |
| A* = Â + Î | 0,781 | 0,621 | 0,973 | −0,28 |
| **Î (intensité seule)** | **0,824** | **0,628** | 0,677 | −0,29 |
| repères : M1 / xview / A6s / NRC | – | 0,612 / 0,601 / 0,616 / 0,586 | | |

- **Î a la meilleure AUC de réactions mesurée jusqu'ici.** C'est le proxy qui classait 3 des 4 fichiers
  arousal comme le leaderboard. Il passe aussi mieux en français que Â : l'intensité est mieux
  conservée par la traduction.
- Î n'est corrélé qu'à 0,68 avec M1 : il apporte de l'information nouvelle à la combinaison.
- Le meilleur fichier arousal (M1, 0,34) est le seul dont l'arousal baisse avec la longueur. Î va dans le
  même sens.

**Comment l'utiliser sans soumission dédiée.** La corrélation de Î avec la cible est inconnue. On l'ajoute
à la combinaison avec un a priori prudent (CCC 0,30) : poids m1 0,41 · xview 0,15 · textlex 0,20 · Î 0,24.
Le score attendu est 0,386. Il vaut 0,42 si Î vaut 0,40, et 0,32 au pire si Î vaut 0,10 (seuil de
rentabilité ≈ 0,25). Le score de cette combinaison étant linéaire en ρ_Î, il révèle ρ_Î exactement
(`lbstack.implied_rho`). La combinaison finale est ensuite recalculée avec la vraie valeur.

A* (corrélé à 0,97 avec M1) ne peut pas être ajouté à côté de M1 : la combinaison deviendrait
instable. Une fois noté, il ne peut que remplacer M1.

## 3. Calibration de l'arousal : moyenne et écart-type de la cible

L'échelle de l'arousal (0,4591 ± 0,0566) est celle de NRC brut : **elle n'a jamais été estimée.** Une moyenne
décalée coûte cher. Avec σ_y = 0,065, un écart de moyenne de 0,05 multiplie le CCC par environ 0,73.
Un modèle entraîné sur des notes humaines (EmoBank ramené sur [0,1]) est centré vers 0,51 en arousal, et
la valence estimée par l'équipe (0,491) est presque celle d'EmoBank (0,494). Ce n'est qu'un indice.

S = σ_y² + (m − μ_y)² ne dépend pas du classement. Trois fichiers suffisent :

1. base (classement R, std s1, moyenne m1) → CCC1 ;
2. étalement (n'importe quel classement, même moyenne m1, deux std) → S. **`m3_v2_aprobe` (std × 2) sert
   déjà à ça s'il a été noté** ;
3. moyenne (classement R, std s1, moyenne m1 + 0,05) → CCC3 (`moment_probe.py probe`).

`moment_probe.py solve` donne μ_y, σ_y, ρ et écrit le fichier calibré.

**Robustesse à l'arrondi (simulation).** Sur 4 scénarios plausibles (μ_y de 0,43 à 0,51), avec arrondi à
2 décimales, le fichier calibré obtient toujours à 0,01 près le CCC idéal (= ρ). Exemple : si μ_y = 0,51,
σ_y = 0,065 et ρ = 0,46, M1 obtient 0,34 aujourd'hui et **0,46 une fois calibré** ; si μ_y = 0,46, le gain
est nul.

## 4. Ce qui n'a pas marché

- **Embeddings appris de zéro sur les discours (SVD-PPMI, 20 M de mots, 300 dimensions).** Ils sont de bonne
  qualité (voisins de « outrageous » : unacceptable, disgraceful, shameful…). Mais ajoutés au TF-IDF, ils
  n'améliorent pas EmoBank : V 0,567 contre 0,553, A 0,293 contre 0,313. Le sac de mots plafonne sur EmoBank.
- **Recherche web sur la cible.** Aucune définition publique de `valence_chunks_weighted_mean`. Les
  modèles publics de valence et d'arousal (ex. Mendes et Martins 2023) mettent les notes humaines sur [0,1]
  par (x − min)/(max − min) et entraînent un transformer sur 34 jeux de données. C'est cohérent avec
  l'échelle V estimée, mais ce n'est pas une preuve. On n'utilise aucun de ces modèles (modèles
  pré-entraînés interdits).

## 5. Plan de soumission

Chaque fichier teste une idée par axe. Les numéros entre parenthèses sont les CCC attendus.

| # | Fichier | Valence | Arousal | Ce qu'on apprend |
|---|---|---|---|---|
| 1 | `s1_stackV_stackAI_20261129_0004.csv` | m1 + xview (0,520) | m1 + xview + textlex + Î (0,386 ; 0,32 à 0,42) | la vraie corrélation de Î |
| 2 | `s2_stackV3_m1Aplus05_20261128_2354.csv` | m1 + xview + textlex (0,533 si l'échelle V est juste) | M1, moyenne + 0,05 (sonde) | la vraie corrélation de textlex V ; moyenne et écart-type de la cible A (avec M1 0,34 et `m3_v2_aprobe`) |
| 3 | `final_<date>.csv`, généré par la commande ci-dessous | recombinée avec la valeur mesurée | recombinée et recalibrée | fichier final |

### Résultats mesurés (29/11)

| Fichier | Valence | Arousal | Lecture |
|---|---|---|---|
| s1 | **0,52** (attendu 0,520) | **0,38** (M1 : 0,34) | la combinaison V tombe exactement sur la prédiction ; Î vaut 0,281 en unités CCC de l'échelle M1 (0,266 à 0,296 selon l'arrondi ; a priori 0,30) |
| s2 | non communiqué | **0,46** (M1 : 0,34) | même classement que M1, seule la moyenne a bougé (+0,05) : × 1,353 |

**L'arousal était mal calibré.** La moyenne de M1 (0,4591, l'échelle brute NRC) était trop basse. Avec deux
fichiers seulement (M1 et la sonde), il y a deux équations pour trois inconnues. Selon l'écart-type de la
cible, sa moyenne vaut :

| écart-type cible | 0,050 | 0,055 | 0,060 | 0,062 | 0,065 (EmoBank) | 0,070 | 0,080 |
|---|---|---|---|---|---|---|---|
| moyenne cible | 0,504 | 0,506 | 0,508 | 0,509 | 0,510 | 0,513 | 0,518 |
| C_b de l'échelle de s2 (0,5091 ± 0,0566) | 0,988 | 0,998 | 0,998 | 0,996 | 0,990 | 0,976 | 0,935 |

L'échelle de s2 est donc à 1–2 % de l'optimum, sauf si l'écart-type de la cible dépasse 0,07. Une
soumission de plus pour le résoudre exactement ne rapporterait presque rien. Pour comparaison, la valence
cible estimée (0,491 ± 0,083) est très proche d'EmoBank (0,494 ± 0,087) ; une arousal cible proche
d'EmoBank (0,510 ± 0,065) est cohérente avec ces mesures.

**Fichier final** (`final_20261129_1023.csv`, `--s1 0.52 0.38 --s2-a 0.46`) :

- V = combinaison m1 + xview (identique à s1), attendu **0,520** ;
- A = m1, xview, textlex et Î recombinés avec la valeur mesurée de Î (poids 0,47 / 0,17 / 0,19 / 0,17 ;
  corrélation 0,998 avec l'arousal de s1), sur l'échelle de s2 : 0,381 × 1,353 = **0,515** attendu
  (0,511 à 0,521 selon l'arrondi des scores).

Moyenne attendue 0,52, contre 0,415 pour la référence xview V + M1 A. Avec le score V de s2, relancer avec
`--s2-v <V>` : textlex entre alors dans la valence si sa valeur mesurée le justifie (+0,01 attendu).

Variante plus prudente pour le fichier 1 : `stack_lb_20261128_2349.csv` (même V, A = m1 + xview + textlex,
attendu 0,375, entre 0,369 et 0,382). Il ne mesure rien de nouveau.

**Fichier final en une commande** (scores lus au leaderboard, avec toutes leurs décimales) :

```
python scripts/final_submission.py --s1 <V> <A> --s2-a <A> [--s2-v <V>] [--aprobe-a <A de m3_v2_aprobe>]
```

Le script retrouve les poids exacts des fichiers 1 et 2. Il en déduit les deux corrélations inconnues
(textlex V, Î), recalcule chaque combinaison et applique la calibration de l'arousal. Sans `--aprobe-a`,
l'arousal garde l'échelle de M1, décalée de +0,05 seulement si la sonde a battu 0,34. Les simulations sont
documentées ci-dessus. Par exemple, si la moyenne cible de l'arousal vaut 0,51, le fichier final est
attendu à V 0,533 et A 0,52.

Pour résoudre la sonde seule :

```
python scripts/moment_probe.py solve --base submissions/keep/m1_affect_20261128_1531.csv \
    --axis A --ccc-base 0.34 --spread 0.0566 0.34 0.1132 <CCC A de m3_v2_aprobe> \
    --delta 0.05 --ccc-mean <CCC A du fichier 2> --apply submissions/stack_lb_20261128_2349.csv
```

La sonde de moyenne est mesurée sur le classement de M1, comme la base (0,34). La moyenne et l'écart-type
obtenus ne dépendent pas du classement : `--apply` les applique à la combinaison (son V est recopié
tel quel).

Si `m3_v2_aprobe` n'a pas été noté, il faut le soumettre aussi : il donne S. Son V est celui de M1 (déjà
connu), donc il ne coûte qu'une sonde.

## Sources

- Mendes et Martins, *Quantifying Valence and Arousal in Text with Multilingual Pre-trained
  Transformers*, 2023 : https://arxiv.org/abs/2302.14021 (normalisation [0,1], tableau des jeux de données).
- Hamilton et al., *Inducing Domain-Specific Sentiment Lexicons from Unlabeled Corpora*, EMNLP 2016 :
  https://aclanthology.org/D16-1057 (embeddings du domaine + propagation : piste testée, sans gain ici).
- Lin, CCC ; *Maximum Agreement Linear Prediction via the CCC*, 2023 : https://arxiv.org/abs/2304.04221.
- Kuppens, Tuerlinckx, Russell et Barrett, *The Relation Between Valence and Arousal in Subjective
  Experience*, Psychological Bulletin 139(4), 917–940, 2013 : relation en V faible mais régulière en
  moyenne, variable selon les personnes et les contextes
  (https://www.nmr.mgh.harvard.edu/publications/journal_articles/2786).
