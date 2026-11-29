# Feature Engineering par Axe (Valence / Arousal) et Pont FR

Journal des experiences menees sur la branche `gemini/axis-features` (a partir de `feat/v6`, commit `34636fb`).
Toutes les evaluations respectent strictement le reglement (aucune cible du concours, aucun sondage du leaderboard, aucune colonne de reaction en entree, aucun modele pre-entraine).

## 1. Selection de colonnes par axe dans le pont (`src/hparis/bridge.py`)

Evaluation sur 16 000 discours anglais de `x_train_final.csv` (validation croisee 3 plis groupes par seance `date`, professeur = score combine v6) et validite sans etiquette (`hparis.validity.run_checks`) sur les discours francais de `data/raw/sample_x_test.csv` (`assemblee`, `senat`).

### Valence

| Variante | Nb cols | Fidelite OOF EN | `neg_frame` rho FR | `vs length` rho FR | Checks FR |
|---|---:|---:|---:|---:|---:|
| `all_148` (v6 initial, avec `glove_mean_*`) | 148 | 0.9247 | -0.046 | +0.147 | 6/6 |
| `no_glove_97` (sans `glove_mean_*` ni doublon) | 97 | 0.9191 | -0.046 | +0.151 | 6/6 |
| `V_focused` | 42 | 0.9078 | -0.077 | +0.066 | 6/6 |
| `V_focused + native_all` (defaut retenu) | 74 | 0.9134 | -0.069 | +0.113 | 6/6 |

### Arousal

| Variante | Nb cols | Fidelite OOF EN | AUC reactions FR | `intensifier` rho FR | `vs length` rho FR | Checks FR |
|---|---:|---:|---:|---:|---:|---:|
| `all_148` (v6 initial, avec `glove_mean_*`) | 148 | 0.8687 | 0.4981 (echec) | +0.174 | +0.041 | 4/5 |
| `no_glove_97` (sans `glove_mean_*` ni doublon) | 97 | 0.8482 | 0.5369 | +0.208 | +0.170 | 5/5 |
| `A_focused` | 41 | 0.7401 | 0.5682 | +0.213 | +0.119 | 5/5 |
| `A_focused + native_aro` (defaut retenu) | 47 | 0.7423 | 0.5751 | +0.196 | +0.098 | 5/5 |

Observation cle : les colonnes `glove_mean_*` augmentent la fidelite apparente en anglais (0.8687 vs 0.7423) mais degradent le transfert vers le francais (AUC des reactions parlementaires = 0.4981 < 0.50). Leur retrait (conforme a `columns.py`) et la selection dediee par axe font passer l'AUC FR de 0.4981 a 0.5751 (+0.0770), avec 5/5 controles reussis.

## 2. Composante d'intensite phrase par phrase pour l'arousal (`src/hparis/intensity.py`)

Extraction sur le texte anglais d'origine, phrase par phrase, de 7 signaux : densite d'intensifieurs, densite de negations, points d'exclamation, mots en majuscules, repetitions (adjacentes et de caracteres), moyenne et maximum de `|valence_warriner - 0.5|`. Combinaison par RidgeCV appris sur EmoBank train+dev, agregee par moyenne ponderee par le nombre de mots (`chunks_weighted_mean`).

| Modele (EN Arousal) | EmoBank OOF sent | EmoBank OOF pseudo | EmoBank test sent | EmoBank test pseudo |
|---|---:|---:|---:|---:|
| `IntensityScorer` seul | 0.2299 | 0.3830 | 0.2330 | 0.3056 |
| `MetaStack` v6 (sans `intensity`) | 0.3751 | 0.5647 | 0.3768 | 0.4365 |
| `MetaStack` v6 + `intensity` | **0.3915** | **0.5676** | **0.3966** | **0.4437** |

Gain net sur EmoBank test : +0.0198 Spearman sur phrases, +0.0072 sur pseudo-discours.

## 3. Adaptation de domaine non supervisée EN -> FR (`src/hparis/bridge.py`)

Testee sur 16 000 discours EN et 16 000 discours FR (sans etiquette), evaluee sur la fidelite EN globale, la fidelite sur le quartile EN le plus proche du francais (`top25`), la validite FR (`sample_x_test.csv`) et la stabilite :

- **(a) Reponderation `p/(1-p)`** (classifieur logistique EN vs FR) : reduit legerement `top25` (0.6588 -> 0.6559 en arousal) et degrade l'AUC FR (0.5751 -> 0.4944). Option `domain_weight=False` par defaut.
- **(b) Alignement par langue (`zscore`, `quantile`, `coral`)** : sur l'arousal, pousse l'AUC FR a 0.62 - 0.64 mais fait exploser la correlation a la longueur (`rho = +0.35 a +0.39 > 0.30`, echec du controle discriminant). Sur la valence, `quantile` est neutre (+0.0005 de fidelite). Option `domain_align="none"` par defaut.
- **(c) Colonnes `native_*` (hors reaction)** : ameliorent les deux axes sans creer de biais de longueur (`V_focused + native_all` : fid 0.9078 -> 0.9134, `top25` 0.8679 -> 0.8745 ; `A_focused + native_aro` : fid 0.7401 -> 0.7423, `top25` 0.6571 -> 0.6588, AUC FR 0.5682 -> 0.5751, `vs length` 0.119 -> 0.098). Active par defaut (`include_native=True`).

## 4. Commandes d'entrainement

```powershell
$env:PYTHONPATH="src"
python -m hparis.intensity
python -m hparis.meta_fit
python -m hparis.ensemble_fit --v6 --out models/ensemble_v6.joblib
```
