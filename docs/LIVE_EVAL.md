# Évaluation en direct (dimanche 16h) : guide de déploiement et de vérification

Ce guide décrit la procédure pour exécuter la prédiction sur une **machine fraîche**, **sans réseau** et **sans réentraîner**, sur 10 000 lignes de `data/raw/x_test_final.csv`.

## 1. Inventaire des besoins à l’inférence

### Fichier modèle requis
- **v7 (recommandé)** : un seul fichier modèle auto-porteur `models/v7_final_s14.joblib` (ou `models/v7_blend.joblib`).
- **v6 (antérieur)** : `models/ensemble_v6.joblib`.
- Les autres fichiers `models/*.joblib` (`emobank_tfidf.joblib`, `emobank_neural.joblib`, `emobank_neural_polit.joblib`, `v7_mimic.joblib`, `nrc_shrinkage.joblib`, `transfer.joblib`, `meta_stack.joblib`, `intensity.joblib`) ne servent qu’à l’assemblage et sont déjà embarqués dans le modèle final.
- **Attention git** : `models/*` (sauf `models/.gitkeep`) et `*.joblib` sont dans `.gitignore`. Il faut donc copier le fichier modèle (`models/v7_final_s14.joblib`) manuellement (clé USB, Drive ou transfert local) dans le dossier `models/` de la machine cible.

### Ressources externes (`data/external`)
- **Aucune** au moment de la prédiction : `models/v7_final_s14.joblib` est auto-porteur (il embarque l'ensemble v5 et l'imitation v7, plongements et tables de mots compris).
- Les lexiques et tables de mots (Warriner, FAN, VADER `SentimentIntensityAnalyzer`, NRC français `FrenchNRCScorer`, NRC v2.1 pour `transfer_sent`) sont sérialisés dans les modèles.
- En revanche, le paquet Python `nltk` doit être installé (pour désérialiser `SentimentIntensityAnalyzer` et `FrenchStemmer`), même si `data/external/nltk_data` n’est pas présent.

### Dépendances Python (`requirements.txt`)
- Cœur inférence : `pandas>=2.2`, `numpy>=1.26`, `scikit-learn>=1.5`, `scipy>=1.11`, `joblib>=1.3`, `lightgbm>=4.3`, `nltk>=3.8`.
- Lecture/écriture et outillage : `pyarrow>=16`, `openpyxl>=3.1`, `pytest>=8.0`, `ruff>=0.5`.

### Colonnes lues
- Le module `hparis.live_predict` appelle `model.required_columns()` et ne charge que ces colonnes via `usecols` (base : `id`, `clean_text`, `source` et les 5 colonnes `nrc_*`, plus les colonnes `transfer` et `bridge` si présentes dans le modèle).
- La lecture et la prédiction se font par morceaux (`--chunksize 2000` par défaut) pour rester sous 1 à 2 Go de RAM.

---

## 2. Procédure pas à pas sur machine fraîche

1. **Cloner le dépôt** et se placer à la racine :
   ```bash
   git clone <url-du-depot> hparis
   cd hparis
   ```
2. **Créer l’environnement Python et installer les dépendances** :
   ```bash
   python -m venv .venv
   # Windows PowerShell :
   .venv\Scripts\Activate.ps1
   # Linux / macOS :
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Placer les données et le modèle** :
   - Copier `x_test_final.csv` dans `data/raw/x_test_final.csv`.
   - Copier `v7_final_s14.joblib` dans `models/v7_final_s14.joblib` (ou `models/ensemble_v6.joblib` pour la v6).
4. **Lancer la commande unique de prédiction v7 (10 000 lignes)** :
   ```powershell
   # Windows PowerShell :
   $env:PYTHONPATH="src"
   python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000 --out submissions/live.csv
   ```
   ```bash
   # Linux / macOS :
   PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000 --out submissions/live.csv
   ```

---

## 3. Durées mesurées (simulation clone frais et v7)

- **v7 (`V7Blend`, `live_predict --nrows 10000`)** : **25,33 s** sur CPU, **525,8 Mo** de RAM maximale (validé avec `pytest` et `ruff` verts).
- **Composante neuronale seule (`emobank_neural` / `emobank_neural_polit`, 10 000 discours découpés en phrases)** : **17,89 s** à **18,0 s**.
- **v6 (`models/ensemble_v6.joblib`, clone propre `.venv-clean`, sans `data/external`)** : **9,72 s** à **10,50 s**, **386,3 Mo** de RAM maximale (`docs/CLEAN_CLONE.md`).
- **Plan B élève (`src/hparis/student.py`, `models/student.joblib`)** : **~4 s** pour 10 000 lignes (colonnes numériques uniquement, sans lecture du texte).

---

## 4. Liste de vérification avant 16h

- [ ] `models/v7_final_s14.joblib` présent et non vide (copié depuis la dernière version v7 validée ; plan B : `models/student.joblib`).
- [ ] `data/raw/x_test_final.csv` présent.
- [ ] `PYTHONPATH=src` défini (ou `pip install -e .` exécuté).
- [ ] `python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000 --out submissions/live.csv` s’exécute sans erreur ni accès réseau.
- [ ] Le fichier `submissions/live.csv` contient exactement 10 000 lignes, 3 colonnes (`id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`), aucun `NaN`, et toutes les valeurs dans `[0, 1]`.

---

## 5. Dépannage rapide et Plan B (`src/hparis/student.py`)

- **Plan B si le modèle complet manque ou si la RAM/le temps manquent** : utiliser le modèle élève distillé (`src/hparis/student.py`, `models/student.joblib`), qui prédit à partir des seules colonnes numériques fournies sans lire le texte (~`4 s` pour `10 000` lignes) :
  ```bash
  PYTHONPATH=src python -m hparis.live_predict --model models/student.joblib --nrows 10000 --out submissions/live.csv
  ```
- **`FileNotFoundError: Model file not found`** : `models/` est ignoré par git. Copier `v7_final_s14.joblib` (ou `student.joblib` en plan B) dans `models/`.
- **`ModuleNotFoundError: No module named 'hparis'`** : définir `PYTHONPATH=src` (ou exécuter `pip install -e . --no-deps`).
- **`ModuleNotFoundError: No module named 'nltk'` (ou `scipy`, `lightgbm`, `joblib`)** : réinstaller avec `pip install -r requirements.txt`.
- **Mémoire saturée (RAM < 2 Go)** : réduire la taille des morceaux avec `--chunksize 1000` ou `--chunksize 500`.
- **Vérifier le modèle complet sur tout `x_test_final.csv`** : passer `--nrows 0` (`python -m hparis.live_predict --nrows 0 --out submissions/final.csv`).

---

## 6. Ré-entraîner depuis zéro

Pour reconstruire intégralement `models/ensemble.joblib` et le manifeste `models/MANIFEST.json` en une seule commande (à partir des données brutes `data/raw/x_train_final.csv` et des ressources externes sous `data/external/`) :

```powershell
# Windows PowerShell :
$env:PYTHONPATH="src"
python -m hparis.train_v6
```

```bash
# Linux / macOS :
PYTHONPATH=src python -m hparis.train_v6
```

Cette commande vérifie d’abord la présence de toutes les ressources externes requises (avec indication de la source officielle en cas d’oubli), puis enchaîne en mémoire :
1. `emobank` (TF-IDF + Ridge sur EmoBank)
2. `transfer_fit` (scoreur NRC/CTX + indices EN sur EmoBank + ParlaSent EN)
3. `meta_fit --shrink 0.01` (MetaStack OOF sans fuite)
4. `ensemble_fit --v6` (assemblage final + pont français/italien)

- **Test de fumée rapide (~34 s)** : `python -m hparis.train_v6 --quick --out %TEMP%\v6_quick.joblib`
- **Durée complète estimée** : ~4 à 6 minutes sur la machine du concours.
- **Sorties** : `models/ensemble.joblib` et `models/MANIFEST.json` (date, graine, versions des ressources, fidélité du pont, durées par étape).

### Vérification de reproduction (29/11)

`python -m hparis.train_v6` lancé de zéro dans un worktree séparé : 595 s (emobank 28 s, transfer 72 s, meta 90 s, ensemble 404 s). Comparé au modèle de feat/v6 sur `sample_x_test` : corrélation 0,997 en valence, 1,000 en arousal (écart maximal 0,057). Mêmes contrôles : validité 11/11/12, AUC 0,497, A~longueur 0,033, Italie 8/8. L'écart en valence vient du modèle `transfer`, réentraîné par `train_v6` alors que la chaîne manuelle réutilisait le fichier existant.
