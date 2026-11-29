# Accélération de l’inférence v6 (`docs/SPEED_V6.md`)

Optimisation de l’inférence de `models/ensemble_v6.joblib` sur 10 000 lignes de `data/raw/sample_x_test.csv` (5 059 EN, 4 941 FR), sans modifier les modèles ni les prédictions.

## Optimisations appliquées

1. **`fr_nrc`** (`src/hparis/fr_nrc.py`) : cache dictionnaire du stemmer Snowball (`_stem_cache`, initialisé paresseusement pour rester compatible avec les objets déjà sérialisés), préfiltrage des premiers mots des expressions multi-mots (`_val_first`, `_aro_first`), suppression du double appel au stemmer en repli, moyenne arithmétique directe.
2. **`emobank` et découpage** (`src/hparis/ensemble_text.py`) : expression régulière `SENTENCE_END` précompilée, chemin direct pour `chunk_words == 1`, déduplication des phrases via `pd.factorize` dans `chunked_model` (32 498 phrases -> 24 328 uniques).
3. **`vader`** (`src/hparis/vader.py`) : déduplication des phrases via `pd.factorize` et remplissage direct de tableaux NumPy (`compound`, `1 - neu`) sans construire de `DataFrame` intermédiaire de dictionnaires.
4. **`transfer_sent`** (`src/hparis/transfer_sent.py`, `src/hparis/features_repro.py`) : filtre `mwe_first` dans `_align_tokens`, table inversée `_WORD_TO_EN_COLS` (un seul passage sur les tokens par segment) et déduplication des segments.

## Temps avant / après (10 000 lignes)

| Composante | Avant (s) | Après (s) | Facteur |
|---|---:|---:|---:|
| `fr_nrc` | 8,125 | 0,968 | x8,39 |
| `emobank` | 5,464 | 3,285 | x1,66 |
| `vader` | 4,769 | 3,850 | x1,24 |
| `transfer_sent` | 3,237 | 2,718 | x1,19 |
| `bridge` | 1,836 | 1,763 | x1,04 |
| `transfer` | 0,816 | 0,811 | x1,01 |
| `warriner` | 0,758 | 0,430 | x1,76 |
| `arousal_lex` | 0,472 | 0,459 | x1,03 |
| `arousal_peaks` | 0,398 | 0,379 | x1,05 |
| `fan` | 0,258 | 0,237 | x1,09 |
| `nrc` | 0,017 | 0,010 | x1,70 |
| **Total `predict()`** | **22,782** | **14,755** | **x1,54** |

## Non-régression

- Écart maximal absolu sur les 10 000 prédictions (`valence`, `arousal`) par rapport à la référence `ensemble_v6.joblib` : **`2,220e-16`** (< `1e-9`).
- Rechargement d’un modèle déjà sérialisé vérifié (`EnsembleScorer.load("models/ensemble_v6.joblib")`).
