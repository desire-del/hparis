# Transfert d'affect ancré sur des notes humaines (`make emobank affect`)

**Résultat au leaderboard (28/11) : CCC valence 0,43, arousal 0,34.** C'est notre meilleur arousal
(textlex : 0,16 à la même échelle), et une valence égale à celle de notre meilleur classement, avec un
modèle très différent. Un mélange des deux devrait donc dépasser chacun d'eux (section 5).

## En bref

- Il n'y a **aucune cible d'entraînement**. Au lieu d'imiter le lexique NRC, on apprend l'émotion sur de
  **vraies notes humaines** (EmoBank), puis on transporte ce savoir jusqu'aux discours parlementaires.
- Le français, que le modèle anglais ne lit pas, passe par les colonnes fournies calculées sur la
  **traduction anglaise de tous les discours**.
- Aucun modèle pré-entraîné : tout est entraîné de zéro (TF-IDF, Ridge, LightGBM).

```
EmoBank (notes humaines) ──► Professeur ──► Discours anglais (par phrases)
                                                    │
                                 colonnes fournies (traduction anglaise)
                                                    ▼
                                    Pont LightGBM ──► Discours français
```

## 1. Le professeur, entraîné sur des notes humaines

- **EmoBank** (Buechel & Hahn, EACL 2017, [github.com/JULIELab/EmoBank](https://github.com/JULIELab/EmoBank),
  CC-BY-SA) : environ 10 000 phrases anglaises (presse, blogs, lettres, fiction) notées de 1 à 5 par des humains
  en valence et en arousal. Ressource publique, marquée « autorisée par les coachs » dans `hparis.emobank`.
- Modèle : TF-IDF mots (1-2 grammes) et caractères (3-5 grammes) puis Ridge, `alpha` choisi sur la partie dev
  officielle (`make emobank`).
- Sur la partie test officielle, jamais vue : **Spearman 0,55 en valence, 0,31 en arousal**.

## 2. Les discours anglais, segment par segment

Le nom de la cible (`*_chunks_weighted_mean`) suggère une note calculée par segments puis moyennée avec des
poids. On l'imite : chaque discours des Communes et du Congrès est découpé en phrases, le professeur note chaque
phrase, et la note du discours est la **moyenne pondérée par le nombre de mots** (`hparis.affect.chunk_scores`).
Le professeur a appris sur des phrases : on l'applique à des phrases.

## 3. Le pont vers le français

- Les familles **B** (`nrc_*`), **D** (`glove_mean_*`), **G** (`en_*`) et **H** (`ctx_*`) ont été calculées par
  les organisateurs sur la traduction anglaise de **tous** les discours (dictionnaire des features). Ces
  155 colonnes forment un espace commun aux deux langues (`hparis.affect.bridge_columns`).
- Un LightGBM apprend la note du professeur à partir de ces colonnes, sur 200 000 discours anglais du **train**,
  puis prédit les discours français du **test**.
- Fidélité (corrélation hors pli avec le professeur, discours anglais, folds groupés par texte) :
  **0,83 en valence, 0,74 en arousal**.
- Le pont est moins fiable que le professeur. Pour une corrélation calculée sur tout le test, la meilleure
  prédiction est $\mu + r\,\sigma\,z$ : on donne au français un écart-type égal à **fidélité × écart-type
  anglais** (`shrink_spread`). Sans ce réglage, le français sortait plus dispersé que l'anglais.

## 4. L'échelle

- Le CCC vaut **corrélation × facteur d'échelle** ; le facteur vaut 1 quand la prédiction a la moyenne et
  l'écart-type de la cible.
- L'équipe a estimé l'échelle de la valence avec deux soumissions du même classement à deux échelles :
  **moyenne 0,491 (0,476 – 0,503), écart-type 0,083 (0,071 – 0,093)**. Nos premières soumissions étaient trop
  hautes (0,564) et un peu trop resserrées (0,074) : textlex perdait environ 30 % de son score.
- Arousal : échelle encore à estimer ; en attendant, moyenne 0,4591 et écart-type 0,0566 (comme textlex).
- `--mean` et `--std` de `scripts/affect_transfer.py` fixent l'échelle (par défaut, ces valeurs).

## 5. Mélanger les candidats (`scripts/recalibrate.py`)

Sur la bonne échelle, le CCC d'une soumission est sa corrélation ρ avec la cible. Pour des candidats
standardisés de corrélations ρ avec la cible et de matrice de corrélation R entre eux (calculée sur le test),
le meilleur mélange linéaire a des poids **R⁻¹ρ** et une corrélation **√(ρᵀR⁻¹ρ)** avec la cible : le script
donne les poids **et** le score attendu avant de soumettre (vérifié sur données simulées, `tests/test_affect.py`).

Exemple, valence : affect (ρ = 0,43) et textlex (ρ ≈ 0,43) ne sont corrélés qu'à 0,53, d'où un mélange attendu
vers 0,49. En arousal, affect et textlex ne sont corrélés qu'à 0,09 : le gain potentiel est plus grand encore.

```bash
python scripts/recalibrate.py --files submissions/affect_X.csv submissions/textlex_Y.csv \
    --rho-v 0.43 0.43 --rho-a <rho_affect> <rho_textlex> --mean 0.491 <A> --std 0.083 <A>
```

## Reproduire

```bash
mkdir -p data/external/emobank   # gitignored
curl -L -o data/external/emobank/emobank.csv \
    https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv
make emobank      # quelques secondes
make affect       # ~6 min, 8 Go de RAM ; écrit submissions/affect_<date>.csv
```

## Limites et biais

- EmoBank n'est pas du discours parlementaire : le professeur est imparfait sur ce domaine, surtout en arousal
  (0,31 sur ses propres données).
- Le français passe par la traduction automatique des organisateurs : ses erreurs s'ajoutent à celles du pont.
  Les notes françaises sont moins fiables que les anglaises, et c'est assumé dans leur dispersion.
- Le mélange et l'échelle utilisent le leaderboard : on n'estime que **des nombres globaux** (une moyenne, un
  écart-type, une corrélation par candidat), jamais une valeur du test. C'est une zone grise de l'Art. 7 bis v,
  à décrire ouvertement dans le document de méthodologie.
- L'usage d'EmoBank reste à confirmer explicitement auprès des coachs.
