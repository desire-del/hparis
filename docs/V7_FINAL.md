# Modèles finaux v7 par préréglage (`hparis.v7_blend`, `--preset s13` / `--preset s14`)

## Principe

Les fichiers finaux sont produits **par le modèle**, en une commande, à partir de
`data/raw/x_test_final.csv` : `V7Blend` charge les trois scoreurs (ensemble v5, ensemble v6,
mimic v7 avec le professeur neuronal « politique + ponctuation »), les applique, puis les combine
avec des constantes stockées dans l'objet sauvegardé.

- **Valence (s13 et s14)** : dans chaque langue (anglais = `uk_commons`, `us_congress` ;
  français = `assemblee`, `senat`), z-score de v5 et du mimic avec les moments de la langue,
  moyenne pondérée (anglais 1 : 1 ; français 2 : 1, car le mimic n'y lit le texte qu'à travers
  le pont de traduction), re-standardisation dans la langue, puis échelle commune
  moyenne 0,50 / écart-type 0,09, bornée à [0, 1]. Les lignes d'une autre langue (Italie)
  reçoivent le mélange 1 : 1 avec les moments globaux.
- **Arousal s13** : moyenne des z-scores globaux de v6 et du mimic, re-standardisée, puis
  moyenne 0,513 / écart-type 0,067, bornée.
- **Arousal s14** : z-score global du mimic seul, même échelle.

Les moyennes et écarts-types (écart-type d'échantillon) de chaque composante, ainsi que
l'écart-type de chaque somme pondérée, ont été calculés **une fois** sur les prédictions des
composantes pour les 372 812 discours du test (statistiques non supervisées, sans aucune
cible). Ils sont des constantes du module (`PRESET_STATS`) et du fichier `joblib` : la note d'un
discours ne dépend donc pas des autres lignes prédites avec lui (10 000 lignes en direct,
morceaux de 2 000 lignes ou test complet donnent les mêmes valeurs).

## Commandes

```bash
# Construire les deux modèles (composantes attendues dans models/)
PYTHONPATH=src python -m hparis.v7_blend build --preset s13 --out models/v7_final_s13.joblib
PYTHONPATH=src python -m hparis.v7_blend build --preset s14 --out models/v7_final_s14.joblib

# Évaluation en direct (10 000 lignes par défaut)
PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s13.joblib --out submissions/live.csv

# Recalculer les constantes depuis les prédictions complètes de chaque composante (audit)
PYTHONPATH=src python -m hparis.v7_blend stats --preset s13 \
    --pred v5=V5.csv --pred v6=V6.csv --pred mimic=MIMIC.csv
```

Composantes : `models/ensemble_v5_candidate.joblib` (v5), `models/ensemble_v6.joblib` (v6,
utilisé par s13 seulement), `models/v7_mimic_polit_punct.joblib` (mimic). Chaque fichier
`v7_final_*.joblib` les embarque : seul lui est nécessaire à la prédiction.

## Vérification (29/11)

- `stats` relancé sur les prédictions complètes des composantes : constantes identiques à
  `PRESET_STATS` pour les deux préréglages.
- Comparaison par `id` avec les fichiers assemblés hors ligne à partir des prédictions
  complètes des composantes (corrélation de Pearson / écart absolu maximal) :

| Vérification | s13 valence | s13 arousal | s14 valence | s14 arousal |
|---|---|---|---|---|
| Panel stratifié (5 000 premières lignes par parlement, 20 000 lignes) | 1,0000000 / 6,6e-08 | 0,9999856 / 1,4e-02 | 1,0000000 / 6,6e-08 | 1,0000000 / 9,5e-08 |
| `live_predict` par défaut (10 000 premières lignes) | 1,0000000 / 2,2e-16 | 1,0000000 / 1,1e-16 | 1,0000000 / 2,2e-16 | 1,0000000 / 0 |

- Durée et mémoire de `live_predict` sur 10 000 lignes (CPU, morceaux de 2 000) :
  s14 13,6 s (pic 461 Mo), s13 27,3 s (pic 637 Mo).

### Limite connue : l'ensemble v6 dépend du morceau

Le mélange lui-même est exact ligne à ligne. En revanche, l'ensemble v6 (arousal de s13
seulement) calcule deux statistiques sur le morceau qu'il reçoit : les écarts-types du mélange
professeur / MetaStack (`combine_scores`, `arousal_teacher_mix`) et l'ajustement des discours
courts (`short_speech`, statistiques par classe de longueur). Ses prédictions changent donc
légèrement selon la composition du morceau (jusqu'à environ 0,03 sur un panel découpé autrement).
Les références ont été produites dans l'ordre du fichier par morceaux de 2 000 lignes, comme
`live_predict` : la commande en direct (10 000 premières lignes) et un passage complet avec
`--chunksize 2000` les reproduisent exactement, comme le montre la deuxième ligne du tableau.
Le préréglage s14 n'utilise pas v6 et ne dépend d'aucun découpage.

- Tests synthétiques (`tests/test_v7_blend.py`) : la recette hors ligne calculée sur un jeu
  complet est reproduite à 1e-12 près, aussi en prédisant un sous-ensemble des lignes.
