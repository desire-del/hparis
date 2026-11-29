# v7 : lancer et réentraîner

## v7 : lancer l’inférence

Prérequis : installer `requirements.txt` et disposer du fichier modèle `models/v7_final_s14.joblib` (les artefacts `models/*.joblib` ne sont pas versionnés dans git).

```bash
# Windows PowerShell : $env:PYTHONPATH="src"
PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000
```

## Réentraîner la v7

```bash
# 1. Professeur neuronal appris de zéro (plongements PPMI+SVD sur nos discours + têtes EmoBank)
PYTHONPATH=src python -m hparis.emobank_neural train
# 2. Adaptation au discours politique (Cochrane 2022, Gennaro & Ash 2022) avec la ponctuation
PYTHONPATH=src python -m hparis.polit_labels --model-path models/emobank_neural_polit_punct.joblib train --punctuation
# 3. Imitation v7 : professeur phrase par phrase + pont français v2 (environ 25 min)
PYTHONPATH=src python -m hparis.v7_mimic fit --teacher neural --teacher-path models/emobank_neural_polit_punct.joblib --bridge v2 --cache data/processed/bridge2_sample.joblib --out models/v7_mimic_polit_punct.joblib
# 4. Modèle final : ensemble v5 + imitation, règle de mélange par langue
PYTHONPATH=src python -m hparis.v7_blend build --preset s14 --v5 models/ensemble_v5_candidate.joblib --mimic models/v7_mimic_polit_punct.joblib --out models/v7_final_s14.joblib
```

Voir [docs/METHOD_V7.md](docs/METHOD_V7.md) et [docs/LIVE_EVAL.md](docs/LIVE_EVAL.md).

## Évaluation en direct (dimanche 16h)

Le modèle final est un seul point de contrôle, `models/v7_final_s14.joblib` (à copier dans `models/`, il n'est pas dans git). Depuis la racine du dépôt, avec `requirements.txt` installé :

```bash
python scripts/run_inference.py train.csv
```

Le script lit les 10 000 premières lignes (`pd.read_csv(path, nrows=10000)`), applique le prétraitement et l'inférence dans `model.predict`, puis écrit `submissions/live.csv`. Mesuré : environ 10 s sur CPU, sans réseau ni ressource externe.
