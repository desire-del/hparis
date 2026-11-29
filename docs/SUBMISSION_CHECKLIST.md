# Checklist de remise et d'exécution en direct (v6)

## 1. Ce que l'on remet

- **Archive de remise** : `dist/hparis_v6_submission.zip` (générée par `python scripts/make_submission_package.py`, 92 fichiers, **9,96 Mo** compressé).
  - Contenu : `src/`, `tests/`, `requirements.txt`, `pyproject.toml`, `README.md`, `COPYING`, `COPYING.LESSER`, `docs/RUN_LIVE.md` (guide en 3 commandes), documentation technique (`docs/*.md`), et `models/ensemble_v6.joblib` (25,65 Mo brut).
  - **Exclusions strictes** : aucun fichier de `data/` (`data/raw/`, `data/external/`, `data/processed/`), aucun cache (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`), aucune soumission temporaire.
  - **Note git** : `dist/` n'étant pas dans `.gitignore`, `dist/hparis_v6_submission.zip` ne doit **jamais** être commité dans git.

## 2. Où se trouve le modèle

- **Chemin local** : `models/ensemble_v6.joblib` (25 652 095 octets).
- **Statut git** : ignoré par `.gitignore` (`models/*` et `*.joblib`), donc absent du dépôt git.
- **Distribution** : embarqué dans `dist/hparis_v6_submission.zip` pour la remise / démo en direct ; à copier manuellement (clé USB ou transfert local) si l'on part d'un `git clone`.
- **Conformité licences et données** :
  - Aucune donnée du concours (aucun texte de discours, aucun `id`, aucun nom de parlementaire) dans `models/ensemble_v6.joblib`.
  - Ressources tierces embarquées (NRC VAD v2.1, French NRC VAD v1, NRC-AIL, Warriner, FAN, VADER, EmoBank, Glasgow, SemEval-2018 V-reg) : usage conforme au cadre académique / concours non commercial ; pas de redistribution publique ni commerciale de l'artefact `.joblib`.

## 3. Plan B si `models/ensemble_v6.joblib` manque

Si le fichier modèle est absent sur la machine d'évaluation :

1. Vérifier la présence des données brutes (`data/raw/x_train_final.csv`) et des ressources externes sous `data/external/` :
   - `emobank/emobank.csv`
   - `semeval2018/SemEval2018-Task1-all-data/English/V-reg/*.txt`
   - `parlasent/` (ParlaSent EN)
   - `nrc_vad/` (NRC VAD v2.1)
   - `fr_nrc/` (French NRC VAD v1)
   - `warriner/` (Warriner et al.)
   - `fan/` (FAN)
   - `glasgow/GlasgowNorms.csv`
   - `nrc_ail/NRC-Emotion-Intensity-Lexicon-v1.txt`
   - `nltk_data/sentiment/vader_lexicon`
2. Lancer le réentraînement complet de zéro (sans réseau) :
   - PowerShell : `$env:PYTHONPATH = "src"; python -m hparis.train_v6`
   - Bash : `PYTHONPATH=src python -m hparis.train_v6`
3. **Durée estimée** : ~10 minutes (595 s mesurés sur la machine du concours : `emobank` 28 s, `transfer` 72 s, `meta` 90 s, `ensemble` 404 s). Option `--quick` (~34 s) pour test de fumée uniquement.
4. Copier ou pointer la sortie (`models/ensemble.joblib`) vers `models/ensemble_v6.joblib`, puis exécuter `live_predict`.

## 4. Questions à poser aux coachs (dimanche 16h)

1. **Format de dépôt HFactory** : le formulaire accepte-t-il une archive `.zip` incluant `models/ensemble_v6.joblib` (~9,96 Mo compressé), ou faut-il remettre uniquement le code `.py` via HFactory et transférer le `.joblib` à part pour la démo ?
2. **Données d'évaluation en direct** : le fichier `x_test_final.csv` est-il déjà présent sur la machine de démo, et peut-on fournir son chemin via `--input` à `python -m hparis.live_predict --nrows 10000` ?
3. **Licences des lexiques embarqués** : confirmer que l'inclusion des tables lexicales académiques (NRC, Warriner, FAN, Glasgow, VADER) dans le modèle sérialisé remis uniquement au jury est bien couverte par l'usage recherche/concours.
4. **Périmètre de la démo (16h-17h)** : l'exécution en direct sur 10 000 lignes suffit-elle sur `x_test_final.csv`, ou faut-il aussi démontrer le pont optionnel sur `x_Italia.csv` (prix international) ?
