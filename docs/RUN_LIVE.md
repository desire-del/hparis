# Exécution en direct (dimanche 16h) : 3 commandes

Guide rapide pour exécuter la prédiction sur **10 000 lignes** depuis l'archive décompressée (`hparis_v6_submission.zip`), **sans réseau**, **sans réentraîner** et **sans `data/external`**.

## Windows (PowerShell)

```powershell
# 1. Créer l'environnement et installer les dépendances
python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Lancer l'inférence sur 10 000 lignes (remplacer <chemin_x_test_final.csv>)
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m hparis.live_predict --model models/ensemble_v6.joblib --nrows 10000 --input "<chemin_x_test_final.csv>" --out submissions/live.csv

# 3. Vérifier le fichier généré (10 000 lignes, 0 NaN, bornes [0, 1])
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -c "import pandas as pd; from hparis.live_predict import validate_submission; df = pd.read_csv('submissions/live.csv'); validate_submission(df, 10000); print('OK:', len(df), 'lignes')"
```

## Linux / macOS (bash)

```bash
# 1. Créer l'environnement et installer les dépendances
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2. Lancer l'inférence sur 10 000 lignes (remplacer <chemin_x_test_final.csv>)
PYTHONPATH=src .venv/bin/python -m hparis.live_predict --model models/ensemble_v6.joblib --nrows 10000 --input "<chemin_x_test_final.csv>" --out submissions/live.csv

# 3. Vérifier le fichier généré (10 000 lignes, 0 NaN, bornes [0, 1])
PYTHONPATH=src .venv/bin/python -c "import pandas as pd; from hparis.live_predict import validate_submission; df = pd.read_csv('submissions/live.csv'); validate_submission(df, 10000); print('OK:', len(df), 'lignes')"
```
