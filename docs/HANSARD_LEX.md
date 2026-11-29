# Lexique de polarité du Hansard (N26)

## Ressource
Lexique `lexicon-polarity.csv` de Rheault, Beelen, Cochrane et Hirst (2016), « Measuring Emotion in
Parliamentary Debates with Automated Textual Analysis », PLoS ONE 11(12) : e0168843. Source officielle :
https://github.com/lrheault/emotion (4 200 lemmes, polarité dans [-1, 1], induite sur le Hansard britannique 1909-2013).
C'est un lexique de recherche publié, pas un modèle. Téléchargé dans `data/external/hansard_lex/` (ignoré par git).
Le dépôt ne précise pas de licence dans son README : usage de recherche avec citation demandée par les auteurs.

## Implémentation
- `src/hparis/hansard_lex.py` : score au niveau phrase (moyenne des mots trouvés par phrase, pondération par nombre
  de mots, polarité ramenée à [0, 1], 0,5 sans mot trouvé, réduction simple des suffixes pour les formes fléchies).
- Câblage : `EnsembleScorer.hansard_lex` (composante `hansard`, valence anglaise), `ensemble_build.build_default(use_hansard_lex)`,
  `ensemble_fit --hansard-lex`, `meta_fit --hansard-lex` (ajoute la composante au méta-modèle), `europarl.py`.
- Tests : `tests/test_hansard_lex.py`.

## Mesures (protocole commun, `meta_fit --shrink 0.01`, mêmes graines)
Corrélation de Spearman, valence anglaise, méta-modèle (avant -> après) :

| jeu | avant | après |
|---|---|---|
| EmoBank train OOF phrases | 0,6058 | 0,6069 |
| EmoBank train OOF pseudo-discours | 0,7309 | 0,7332 |
| EmoBank test phrases | 0,6168 | 0,6128 |
| EmoBank test pseudo-discours | 0,7268 | 0,7276 |
| ParlaSent 3 niveaux | 0,5699 | 0,5799 |
| ParlaSent 6 niveaux | 0,6579 | 0,6664 |
| ParlaSent pseudo-discours | 0,7670 | 0,7733 |

Arousal et français : inchangés (la composante ne touche que la valence anglaise). Le CCC de Lin n'a pas été
mesuré (`meta_fit` rapporte Spearman) : une corrélation ne dit rien de l'échelle.

Poids appris, valence anglaise : sans hansard `nrc 0,007, emobank 0,306, warriner 0,114, vader 0,250, transfer 0,323` ;
avec hansard `nrc 0,000, emobank 0,279, warriner 0,080, vader 0,197, transfer 0,295, hansard 0,149`.

Validité (`validity.run_checks` sur `sample_x_test`, 10 000 lignes, ensemble réentraîné `--v6 --hansard-lex`) :

| mesure | v6 actuel | avec hansard |
|---|---|---|
| contrôles ALL / EN / FR | 11/12, 11/12, 12/12 | 11/12, 11/12, 12/12 |
| AUC réactions ALL / EN / FR | 0,497 / 0,491 / 0,518 | identique (arousal inchangé) |
| valence ~ longueur ALL / EN / FR | 0,163 / 0,026 / 0,180 | 0,208 / 0,021 / 0,261 |
| arousal ~ longueur ALL | 0,033 | 0,033 |
| temps / 10 000 lignes | 19,5 s | 19,4 s |

## Décision : non retenu dans le défaut v6
Le gain est limité à ParlaSent (+0,01, domaine parlementaire) ; EmoBank est plat (test phrases -0,004). Surtout, la
valence française, apprise par le pont depuis le score anglais, voit sa corrélation à la longueur monter de 0,18 à 0,26
(seuil 0,30) : dégradation de validité au-delà du bruit pour un gain humain marginal. Le module et les options
(`--hansard-lex`) restent disponibles, désactivés par défaut. Piste : l'ajouter après avoir figé le pont sur le score sans hansard.
