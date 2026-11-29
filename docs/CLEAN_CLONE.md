# Répétition d’évaluation en direct sur clone propre (N23)

Vérification de bout en bout qu’un clone frais du dépôt (`feat/v6`), muni uniquement de `requirements.txt`, de `models/ensemble_v6.joblib` et de `data/raw` (sans `data/external` ni accès réseau à l’inférence), exécute la prédiction sur 10 000 lignes dans les contraintes de temps et de RAM.

## 1. Protocole exécuté

- **Clone** : `git clone --branch feat/v6 C:\Users\ayoub\Projets\hparis-gemini5 C:\Users\ayoub\Projets\hparis-night16`, puis branche locale `gemini/night-cleanclone`.
- **Environnement** : venv neuf `.venv-clean` (Python 3.12.10, identique à `Hickathon\.venv`), installation unique `pip install -r requirements.txt` (pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, lightgbm 4.7.0, nltk 3.10.4, pytest 9.2.0, ruff 0.17.6).
- **Modèle** : copie unique de `models/ensemble_v6.joblib` (25,65 Mo).
- **Données** : jonction `data/raw` vers `C:\Users\ayoub\Projets\Hickathon\Hi!ckathon-Challenge`. Aucun dossier `data/external` copié.

## 2. Résultats des vérifications

| Vérification | Résultat | Détails |
|---|---|---|
| `ruff check src tests --no-cache` | OK | `All checks passed!` |
| `pytest -p no:cacheprovider -q --tb=short` | KO partiel | 103 passed, 1 failed (`tests/test_speed_v6.py::test_vader_dedup_and_empty`, voir défaut #1) |
| `live_predict --model models/ensemble_v6.joblib --nrows 10000 --out submissions/live.csv` | **OK** | Temps total : **9,72 s** (chargement 2,70 s), RAM max (`peak_wset`) : **386,3 Mo** |
| Validation `submissions/live.csv` | **OK** | 10 000 lignes, colonnes `['id', 'valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean']` (identiques à `y_test_zero.csv`), 0 `NaN`, valence dans `[0,1302 ; 0,8860]`, arousal dans `[0,3641 ; 0,9197]` |
| Audit réseau / téléchargement (`src/hparis/*.py`) | **OK** | Aucun appel `urllib`, `requests`, `urlopen`, `urlretrieve` ni `nltk.download` à l’inférence (uniquement des URL documentaires dans `train_v6.py:55-64`) |

## 3. Défauts relevés et corrections proposées

1. **Test `test_vader_dedup_and_empty` dépendant de `data/external/nltk_data`** (`tests/test_speed_v6.py:42-51`) :
   - *Symptôme* : `VaderScorer()` appelle `SentimentIntensityAnalyzer()`, qui lève `LookupError: Resource 'vader_lexicon' not found` lorsque `data/external` est absent.
   - *Correction proposée* : injecter un analyseur factice (mock de `polarity_scores`) dans `VaderScorer(analyzer=...)` pour ce test unitaire synthétique, ou utiliser `pytest.skip` si `vader_lexicon` est absent.

2. **Décalage entre le modèle par défaut et `models/ensemble_v6.joblib`** (`src/hparis/ensemble.py:50`, `docs/LIVE_EVAL.md:8,50`) :
   - *Symptôme* : `live_predict` cherche `models/ensemble.joblib` par défaut (comme documenté dans `docs/LIVE_EVAL.md`), alors que l’artefact v6 généré et copié est `models/ensemble_v6.joblib`. Sans `--model models/ensemble_v6.joblib`, `live_predict` lève `FileNotFoundError`.
   - *Correction proposée* : documenter `--model models/ensemble_v6.joblib` dans `docs/LIVE_EVAL.md` ou copier/pointer `models/ensemble_v6.joblib` vers `models/ensemble.joblib` lors de la préparation de la démo.

3. **Avertissement de dépréciation pandas 3.1** (`src/hparis/features.py:17`) :
   - *Symptôme* : `Pandas4Warning: Series.dt.dayofweek is deprecated` lors de l’installation fraîche de `pandas>=2.2` (installe `pandas 3.1.1`).
   - *Correction proposée* : remplacer `d.dt.dayofweek` par `d.dt.day_of_week`.
