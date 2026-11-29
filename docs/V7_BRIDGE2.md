# Mimic v7 : professeur neuronal et pont v2 (`hparis.bridge_v2`)

## Changements

1. **Professeur anglais** : `--teacher neural` remplace le professeur TF-IDF par
   `DualAxisNeuralModel` (`models/emobank_neural.joblib`, plongements PPMI+SVD appris de
   zéro, cf. `docs/V7_TEXT_MODEL.md`). Toujours appliqué phrase par phrase, moyenne pondérée
   par le nombre de mots, sur l'échelle brute `(note - 1) / 4` sans écrêtage
   (`RatingScaleTeacher`). Le professeur TF-IDF reste l'option par défaut.
2. **Pont v2** (`--bridge v2`) :
   - *Validation adverse par colonne* : AUC (repliée dans [0,5 ; 1]) de la séparation
     discours anglais / français avec une seule colonne, 20 000 discours de chaque langue
     tirés de `x_train_final`. Seuil : AUC > 0,70 = colonne non comparable entre langues.
   - *Entrées* : toutes les colonnes calculées sur la traduction anglaise (`nrc_V/A/D_*`
     pour les deux cibles, indicateurs de couverture, `glove_mean_*` fournis, `en_*`,
     `ctx_*`) et seulement les `native_*` d'AUC <= 0,70. Jamais d'indice de réaction.
   - *Régresseur* : LightGBM, moyenné avec un `MLPRegressor` (entrées et cible
     standardisées, couches (128, 64), arrêt précoce) quand cela améliore la fidélité
     hors pli. Sortie sur l'échelle brute du professeur.
3. **Échelle de sortie** inchangée : moyenne brute conservée, écart-type global (tous
   parlements ensemble, `sample_x_test`) ramené à celui des notes humaines EmoBank.

## Colonnes signalées (AUC > 0,70)

| Colonne | AUC | Décision |
|---|---|---|
| `native_nonascii_character_fraction` | 0,889 | retirée |
| `native_first_singular_density` | 0,751 | retirée |
| `native_address_density` | 0,723 | retirée |
| `native_char_punctuation_fraction` | 0,718 | retirée |
| `native_sentence_length_skew` | 0,706 | retirée |
| `native_long_word_fraction` | 0,705 | retirée |
| `en_pronoun_i_density`, `nrc_V_q90`, `nrc_V_max`, `nrc_hit_count_log`, `glove_mean_34`, `nrc_D_max`, `ctx_valence_abs_neutral_q90`, `ctx_emotional_run_max`, `nrc_A_q90`, `nrc_V_fraction_above_060`, `nrc_A_max` | 0,705 – 0,730 | conservées (mesurées sur la traduction ; les max / q90 / nombre de hits dépendent surtout de la longueur) |

173 entrées sur 179 candidates.

## Fidélité hors pli (Pearson, GroupKFold 5 plis par séance, 150 000 discours anglais UK/US, professeur neuronal)

| Pont | Valence | Arousal |
|---|---|---|
| colonnes v7 (`--glove --extra`, LGBM / LGBM+Ridge) | 0,909 | 0,794 |
| colonnes v2, LightGBM seul | 0,909 | 0,821 |
| colonnes v2, LightGBM + MLP | **0,916** | **0,839** |

## Validité (`sample_x_test`, `hparis.validity.run_checks`)

11/12 en ALL, EN et FR ; le test externe (AUC des indices de réaction) reste sous 0,5.

## Reproduction

```bash
python -m hparis.bridge_v2 sample          # échantillon anglais noté par le professeur (cache)
python -m hparis.v7_mimic fit --teacher neural --bridge v2 --per-source 75000 \
    --cache data/processed/bridge2_sample.joblib --out models/v7_mimic_neural_bridge2.joblib
python -m hparis.live_predict --model models/v7_mimic_neural_bridge2.joblib --nrows 10000
```
