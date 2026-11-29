# Journal scientifique : ressources humaines et perte CCC pour l’arousal (tâche N8)

## Objectif

Améliorer la composante d’arousal (en particulier en anglais) sans dégrader les contrôles de validité sur `data/raw/sample_x_test.csv` (notamment l’AUC sur les réactions de l’auditoire et la corrélation avec la longueur `|rho(A, log_n_words)| < 0,30`).

## Ressources externes obtenues et licences

1. **Glasgow Norms** (Scott, Keitel, Becirspahic, Yao & Sereno, 2019, *Behavior Research Methods*, 51(3), 1258-1270)
   - Source officielle : OSF `b84kh` (`https://osf.io/b84kh/`), fichier `data/external/glasgow/GlasgowNorms.csv` (5 553 mots anglais, notes d’arousal sur 1-9).
   - Licence : **CC BY 4.0** (Creative Commons Attribution 4.0 International).
2. **NRC Emotion Intensity Lexicon / NRC-AIL v1** (Mohammad, 2018, *LREC*)
   - Source officielle : `https://saifmohammad.com/WebPages/AffectIntensity.htm`, fichier `data/external/nrc_ail/NRC-Emotion-Intensity-Lexicon/NRC-Emotion-Intensity-Lexicon-v1.txt` (9 829 entrées anglaises, intensités dans [0, 1] sur 8 émotions).
   - Licence : **Usage non commercial uniquement (recherche et éducation)**, Copyright 2020 National Research Council Canada (NRC).
3. **SemEval-2018 Task 1 : Affect in Tweets** (Mohammad, Bravo-Marquez, Salameh & Kiritchenko, 2018, *SemEval-2018*)
   - Source officielle : `https://saifmohammad.com/WebDocs/AIT-2018/AIT2018-DATA/SemEval2018-Task1-all-data.zip`, sous-tâches anglaises `V-reg` (2 567 tweets) et `EI-reg` (12 634 tweets sur 4 émotions : anger, fear, joy, sadness).
   - Licence : **Usage de recherche et d’éducation (non commercial)**.

---

## Expérience 1 : Composante lexicale Glasgow + NRC-AIL vs `intensity`

- **Hypothèse** : La composante `intensity` actuelle (indices de surface : majuscules, points d’exclamation, intensifieurs + Ridge sur EmoBank) corrèle fortement avec la longueur (`A~len = 0,4517` sur EN, `0,4254` après méta-modèle) et dégrade l’AUC des réactions EN (`0,4721`). Remplacer `intensity` par des normes lexicales humaines d’arousal (Glasgow) et d’intensité émotionnelle à haute activation (NRC-AIL : max sur `anger`, `fear`, `joy`, `surprise`), agrégées phrase par phrase avec pondération par la longueur, devrait supprimer le biais de longueur et améliorer l’AUC.
- **Mesures (composantes individuelles, `sample_x_test.csv` EN et EmoBank test)** :
  - `intensity` : `eb_te_s = 0,2412`, `eb_te_p = 0,3056` | `AUC_en = 0,4721`, `A~len_en = 0,4517`
  - `glasgow` : `eb_te_s = 0,1602`, `eb_te_p = 0,2016` | `AUC_en = 0,4904`, `A~len_en = 0,1040`
  - `nrc_ail` (4 émotions hautes) : `eb_te_s = 0,1546`, `eb_te_p = 0,2689` | `AUC_en = 0,5336`, `A~len_en = -0,1943`
- **Mesures (méta-modèle `simplex_ridge`, `shrink = 0,05`)** :

| Configuration EN arousal | `eb_oof_s` | `eb_oof_p` | `eb_te_s` | `eb_te_p` | `AUC_all` | `AUC_en` | `A~len_en` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sans `intensity` | 0,3746 | 0,5562 | 0,3742 | 0,4603 | 0,5024 | 0,4563 | 0,2636 |
| Avec `intensity` (avant) | **0,3910** | **0,5618** | **0,3956** | 0,4643 | 0,5057 | 0,4608 | 0,4254 (échec) |
| `glasgow` + `nrc_ail` (après) | 0,3804 | 0,5568 | 0,3758 | **0,4725** | **0,5133** | **0,4720** | **0,1723** (OK) |

- **Décision** : **Intégré** dans `hparis.arousal_lex` (`ArousalLexScorer`) et `DEFAULT_COMPONENTS["en"]["arousal_score"]` de `meta.py` (remplacement de `intensity` par `glasgow` et `nrc_ail`). Gain sur `eb_te_p` (+0,0082), `AUC_all` (+0,0076), `AUC_en` (+0,0112), et correction complète du biais de longueur (`0,4254 -> 0,1723 < 0,30`).

---

## Expérience 2 : Ajout de SemEval-2018 (V-reg et EI-reg) dans `hparis.emobank`

- **Hypothèse** : Ajouter des tweets annotés en valence (`V-reg`) et en intensité émotionnelle (`EI-reg`, rescalés sur l’échelle EmoBank 1-5 par standardisation) à l’entraînement TF-IDF + Ridge améliore la généralisation.
- **Mesures (Spearman sur EmoBank `test`, AUC réactions EN sur `sample_x_test`)** :
  - Valence : base `0,5527` -> avec `V-reg (w=0,5)` : **`0,5636`** (+0,0109).
  - Arousal : base `0,3132` -> avec `EI-reg 4 émotions (w=0,5)` : `0,2902` ; avec `EI-reg 3 émotions (w=0,5)` : `0,2977`. AUC réactions EN : `0,4517 -> 0,4268`.
- **Décision** : **Rejeté pour l’arousal** (`EI-reg` dégrade à la fois EmoBank test et l’AUC parlementaire EN, car l’intensité d’émotions sur Twitter ne coïncide pas avec l’arousal parlementaire). `emobank.py` est laissé intact.

---

## Expérience 3 : Optimisation directe de `1 - CCC` dans `hparis.meta`

- **Hypothèse** : Minimiser directement `(1 - CCC(y, Xw)) + shrink * ||w - 1/p||^2` sous contrainte convexe (`w >= 0, sum(w) = 1`) corrige la sous-dispersion des moindres carrés et augmente le CCC hors pli.
- **Mesures (avec `glasgow` + `nrc_ail`, `shrink = 0,05`)** :
  - `simplex_ridge` (MSE) : Valence `CCC te_s = 0,5997`, `te_p = 0,7076` ; Arousal `CCC te_s = 0,4066`, `te_p = 0,4349` ; Validité `AUC_all = 0,5133`, `AUC_en = 0,4720`, `A~len_en = 0,1723`.
  - `simplex_ccc` (1 - CCC) : Valence `CCC te_s = 0,5955`, `te_p = 0,7030` ; Arousal `CCC te_s = 0,4164`, `te_p = 0,4578` (+0,0229 CCC) ; Validité `AUC_all = 0,4985`, `AUC_en = 0,4517`, `A~len_en = 0,1613`.
- **Décision** : `fit_simplex_ccc` et le mode `simplex_ccc` sont **ajoutés et testés** dans `meta.py` et `meta_fit.py`, mais **`simplex_ridge` reste le mode par défaut** car `simplex_ccc` concentre 87 % du poids sur `emobank` (0,42) et `transfer` (0,45), ce qui fait repasser `AUC_all` sous 0,50 (0,4985).
