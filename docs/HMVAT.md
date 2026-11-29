# HMVAT : Hierarchical Multi-View Affect Transformer

*29/11 · code : [src/hparis/hmvat/](../src/hparis/hmvat/) (`views`, `config`, `tokenize`, `data`,
`model`, `losses`, `train`, `infer`, `calibrate`, `evaluate`), CLI [scripts/hmvat.py](../scripts/hmvat.py),
configuration [configs/hmvat.toml](../configs/hmvat.toml), tests [tests/test_hmvat.py](../tests/test_hmvat.py),
résultats générés : [reports/hmvat_results.md](../reports/hmvat_results.md).*

```
make hmvat-prepare     # cache : features z robustes, scores de familles, chunks tiktoken (~1,5 min)
make hmvat-smoke       # T1..T5 de bout en bout sur 3 000 discours (~3 min, CPU)
make hmvat-t3          # tabulaire ; ses checkpoints de phase donnent aussi T1 et T2
make hmvat-t4 / hmvat-t5
make hmvat-t6 RUNS="models/hmvat/T3_s42 models/hmvat/T3_s7 ..."
python scripts/hmvat.py submit --run models/hmvat/T6 --method robust --reference team
make hmvat-report      # reports/hmvat_results.md
```

**Résumé.** Trois Transformers initialisés aléatoirement (features, texte hiérarchique, fusion), entraînés
sans aucune étiquette par six objectifs. Le score de valence / d'arousal ne voit **jamais** les colonnes
qui servent de professeurs (NRC, `ctx_`, experts rhétoriques et `!`) : il doit retrouver leur consensus à
partir des autres vues. C'est le mécanisme qui a donné le meilleur fichier de valence de l'équipe (xview,
0,49). HMVAT est un candidat de plus, pas une garantie : sans étiquettes, seul le leaderboard tranche, et
plusieurs objectifs demandés se révèlent redondants ou non identifiables (section 10).

**Verdict du 29/11.** Sur CPU et avec moins d'une époque par variante, HMVAT reproduit le signal de xview en
valence (corr. 0,76 à 0,85) sans le dépasser sur les critères de lecture. Son arousal n'est pas stable d'une
graine à l'autre (0,09). Ajouté au stack de l'équipe, il ne gagnerait au mieux que quelques millièmes. **La
soumission finale recommandée reste celle de l'équipe** (`final_20261129_1023.csv`). Les apports d'HMVAT sont
méthodologiques : vue aveugle sans fuite, protocole d'évaluation sans étiquettes, et trois résultats négatifs
documentés (T1 = longueur, latents redondants, effondrement de la consistency normalisée), plus un quatrième :
la branche texte apprise de zéro ne transfère aucun affect sur EmoBank (Spearman ≈ 0 en dev et en test).

## 1. Ce que l'analyse du dépôt impose

| Constat (fichier) | Conséquence pour HMVAT |
|---|---|
| Aucune cible d'entraînement ; métrique = CCC de Lin (`evaluate.py`) | classer d'abord, calibrer ensuite (module séparé) |
| Le student qui voit ses professeurs les recopie (rank : pair acc 1,000) ; le cross-view (xview) a le meilleur V au LB (`rankmodel.py`, LB_STACK) | voie affective « aveugle » : professeurs retirés des entrées |
| `ctx_` est calculé avec les mêmes recherches NRC (C reconstruit NRC A à 0,91, CPAR_V2) ; L–C 0,70 en valence | L et C forment **une seule source** de préférences (LC) |
| `parenthesis_density` = indice de didascalies (0,99) ; colonnes de réactions | réservées : ni entrée, ni supervision (`validity.RESERVED`) |
| Familles d'arousal quasi indépendantes (corr. L/C/R entre 0,05 et 0,13 sur le train) | consensus d'arousal faible : attendre un signal A plus faible que V |
| Écarts de niveau entre parlements non identifiés par un ranking intra-parlement (CPAR_V2 §2) | choix explicite des covariables de nuisance (section 10) |
| Split grouppé par texte (`cpar.grouped_split`, 5 % du train) | même split pour toutes les validations internes |
| Règlement Art. 7 / 7 ter | pas de poids pré-entraînés ; **pas de GPU personnel** (section 9) |

## 2. Architecture (`model.py`, 7,7 M de paramètres avec le texte, 0,95 M sans)

- **Feature Transformer.** Un token par variable : `e_j = x_j W_j + b_j + g_groupe(j)`. Valeur manquante ou
  repli à 0,5 (`mask_defaults`) → `[MISS]_j` appris ; valeur masquée → `[MASK]` partagé. 13 groupes lus sur les
  vraies colonnes (`views.group_of`) : `length`, `lexstyle`, `punct`, `exclam`, `nrc_V/A/D`, `nrc_cov`, `ctx_V`,
  `ctx_A`, `rhet_native`, `rhet_en`, `glove`. Les 50 dimensions GloVe ne sont pas interprétables une à une
  (invariance par rotation) : le bloc est projeté en 4 tokens. Normalisation : z robuste (médiane, IQR/1,349)
  calculé sur la partie train, écrêté à ±5. d = 128, 4 têtes, 3 couches, FFN 256, dropout 0,1, pré-norm.
- **Text Transformer.** Chunks de 128 tokens tiktoken, `[CLS]` + positions apprises + masque de padding,
  3 couches → un vecteur par chunk, puis 1 couche sur les chunks du discours (contexte discursif). Tête MLM liée
  aux embeddings. Aucun discours n'est tronqué (max 706 tokens = 6 chunks).
- **Cross-View Transformer** (2 couches) sur `[VAL]`, `[ARO]`, `[CTX]` + résumés par groupe des tokens de la vue
  aveugle + vecteurs de chunks. Score local `v_c = head(LN(VAL + P h_c))`, agrégé par moyenne, pondération par
  nombre de tokens (défaut) ou attention apprise. Sans texte : `s = head(LN(VAL))`.
- **Décodeurs.** Cibles de valence depuis `[VAL, CTX]`, d'arousal depuis `[ARO, CTX]`, dominance depuis les
  trois, et un **décodeur à un facteur** : `famille_k ≈ softplus(a_k) · s_axe + r_k(couverture NRC)`. Les
  scores ne sont donc pas « supposés » affectifs parce que les tokens s'appellent VAL / ARO : `s_V` doit porter le
  facteur commun aux familles de valence, avec une saturation positive (orientation).

## 3. Apprentissage sans vérité terrain (`losses.py`, `train.py`)

`L = λ1 L_mfm + λ2 L_mlm + λ3 L_xview + λ4 L_rank + λ5 L_cons + λ6 L_var`, λ = 1 / 1 / 2 / 0,5 / 0,1 / 0,1.

| Objectif | Ce qui est fait | Garde-fou |
|---|---|---|
| Masked feature modelling | 30 % des valeurs observées masquées + une famille entière pour 50 % des discours + toutes les colonnes professeurs pour 15 % ; Huber | les manquants ne sont jamais des cibles |
| MLM | 15 % des tokens (80/10/10) ; phase 1 dédiée | — |
| Cross-view | décodeurs appliqués à la passe **aveugle** (professeurs absents des entrées, retirés et non masqués) | test `test_blind_scores_ignore_teacher_values` |
| Ranking | préférences intra-batch (même parlement), logistique pondérée par la confiance (section 4) | — |
| Consistency | deux passes aveugles perturbées : dropout de 10 % des features, retrait de la vue GloVe ou texte (p = 0,1), `[MASK]` sur 10 % des tokens (15 % quand la MLM est active, la MLM est alors calculée sur cette passe) | les mots de négation (63 ids FR/EN) ne sont jamais masqués ; pas de suppression de mots |
| Variance | hinge VICReg sur l'écart-type par dimension de VAL/ARO/CTX et sur celui des deux scores | aucune décorrélation V–A imposée |

**Équilibrage.** Les pertes MFM, MLM, cross-view et ranking sont divisées par leur moyenne mobile (EMA) : les
λ deviennent des poids relatifs, la MLM (≈ 10 nats au départ) ne domine plus. Variance et consistency gardent
leur λ brut : elles tendent vers 0, et la normalisation multiplierait leur gradient jusqu'à ×1 000. Les normes de
gradient de chaque objectif sont journalisées (`g_<objectif>` dans les logs, tous les `eval_every` pas).

**Phases** (warmup 5 % + cosinus chacune) : `ssl` (MFM + MLM), `xview` (+ cross-view), `affect` (+ ranking,
variance, consistency). Les objectifs auto-supervisés restent actifs ensuite. AdamW, lr 3e-4, wd 1e-2 (hors
embeddings, biais et normes), clip 1,0, BF16 sur GPU s'il est autorisé, FP32 sur CPU. Checkpoint à chaque fin de
phase et tous les 400 pas. Graines fixées.

**Données.** Batchs construits par parlement × quartile de longueur (padding réduit, paires de longueurs
variées), discours tirés avec une probabilité ∝ 1/√(copies) pour que les formules répétées ne dominent pas.
Seul le batch courant est sur le device. Tokenisation faite une fois et mise en cache.

## 4. Préférences pondérées par la confiance

Pour chaque axe, deux sources : **LC** (moyenne des familles NRC L et contextuelle C, une seule source car
mêmes recherches NRC) et **R** (rhétorique / exclamation). Score de famille = moyenne des z robustes signés de
ses membres (membres et signes de CPAR V2). Pour une paire (i, j) du même batch :
`q = Σ u_s σ(Δ_s) / Σ u_s` avec `u_s = min(fiabilité_i, fiabilité_j)` (nombre de mots NRC pour LC, nombre de
mots pour R) ; confiance `c = (1 − désaccord) × disponibilité × (0,25 + 0,75 |2q − 1|) × √(poids doublons)`.
Les paires avec `c < 0,05` sont écartées ; perte logistique souple pondérée par `c`.
Les deux sources sont traitées comme deux votes, pas sept : les indicateurs d'une même famille sont fortement
corrélés et ne comptent pas comme des sources indépendantes.

## 5. Modélisation hiérarchique (MIL faiblement supervisé)

Le nom de la cible (`*_chunks_weighted_mean`) indique une moyenne pondérée de scores de segments. HMVAT produit
un score par chunk et l'agrège ; les contraintes (cross-view, ranking) portent sur le score du discours. Le
découpage officiel est inconnu : les chunks tiktoken de 128 tokens ne prétendent pas le reproduire, et la
pondération par nombre de tokens n'est qu'une hypothèse (les variantes `mean` et `attention` sont
configurables : `--set model.pooling=attention`).

## 6. Variantes et ablations

| Variante | Contenu | Commande |
|---|---|---|
| T1 | Feature Transformer + MFM ; score = imputation MFM des colonnes professeurs (toutes masquées), puis formule des familles | checkpoint `ssl` du run T3 |
| T2 | + cross-view | checkpoint `xview` du run T3 |
| T3 | + ranking pondéré + variance | `make hmvat-t3` |
| T4 | + Text Transformer hiérarchique | `make hmvat-t4` |
| T5 | + MLM + consistency | `make hmvat-t5` |
| T6 | ensemble de graines (harmonisation z robuste) + calibration | `make hmvat-t6 RUNS=...` |

T1 et T2 sont lus sur les phases du run T3 (mêmes pas, même graine) : une ablation emboîtée, sans
réentraînement. Budget commun : 500 / 500 / 1 000 pas de 128 discours (≈ 260 000 discours vus, < 1 époque).

## 7. Calibration (`calibrate.py`)

Le ranking n'identifie ni la moyenne ni l'échelle : `CCC = ρ × C_b` et `C_b` ne dépend que des deux premiers
moments. La calibration est donc séparée du modèle, monotone, et chaque référence porte son hypothèse :

| Référence | Hypothèse |
|---|---|
| `team` (défaut) | V 0,491 ± 0,083 (sonde d'échelle : deux scores LB du même classement, moments globaux uniquement) ; A 0,5091 ± 0,0566 : moyenne relevée de +0,05 après la sonde s2 du 29/11 (même classement que M1, CCC A 0,34 → 0,46). C'est l'échelle du fichier final prévu, donc CCC_LB ∝ ρ et le fichier peut entrer dans le stack (`lbstack`) |
| `team_v1` | ancienne échelle (A 0,4591 ± 0,0566 = NRC brut sur le test), gardée pour la traçabilité |
| `nrc` | moments de la moyenne NRC sur le test : sans étiquette, mais NRC n'est pas la cible |
| `custom` | moyenne / écart-type fournis |

Transformations : `affine` ; `robust` (défaut : z par médiane / MAD, winsorisé à ±4, puis affine, pour que
quelques formules extrêmes ne gonflent pas l'écart-type) ; `quantile` (seulement si la distribution de référence
est justifiée, ce qui n'est pas le cas de NRC). Aucune forme uniforme ou gaussienne n'est imposée.
Ensembles : chaque modèle est mis en z robuste avant la moyenne. Ni labels cachés ni sondes LB
supplémentaires ne sont utilisés par HMVAT.

## 8. Évaluation non supervisée (`evaluate.py`)

**Aucun de ces nombres n'estime le CCC officiel.** Un CCC calculé contre les professeurs mesurerait la
fidélité aux professeurs, pas à la cible.

- Discours mis de côté (split grouppé) : R² de reconstruction MFM par groupe (aléatoire / groupe entier), R²
  cross-view des familles depuis la passe aveugle, accord pondéré avec les préférences retenues,
  effondrement (écart-type des scores, écart-type minimal par dimension, rang effectif de VAL/ARO/CTX),
  redondance (corr(s_V, s_A), R² linéaire hors échantillon de ARO depuis VAL et de CTX depuis VAL + ARO).
- Test (features seulement) : AUC des réactions de l'hémicycle stratifiée par parlement × longueur
  (`auc_any_bal`, proxy valable pour l'**arousal seulement**) ; corrélations de lecture avec M1 (EmoBank),
  xview, textlex, NRC ; moyennes par parlement ; part de variance portée par les formules ; corrélation avec la
  longueur ; robustesse au retrait d'une vue (texte, GloVe, rhétorique, 20 % des features) ; stabilité entre graines.

### Résultats (29/11, CPU, graine 42 sauf mention)

Tableau complet et à jour : [reports/hmvat_results.md](../reports/hmvat_results.md). Corrélations de Pearson sur
les 372 812 discours du test. Les lignes « existants » donnent les repères : leurs CCC au leaderboard sont connus.

| Modèle | V : corr. M1 | V : corr. xview | A : corr. M1 | A : AUC réactions | A : corr. NRC A | corr. longueur V / A |
|---|---|---|---|---|---|---|
| M1 (LB V 0,43 · A 0,34) | 1 | 0,59 | 1 | **0,612** | 0,08 | 0,01 / −0,25 |
| xview (LB V 0,49 · A 0,23) | 0,59 | 1 | 0,28 | 0,601 | 0,49 | −0,23 / 0,14 |
| textlex (LB V 0,30 · A 0,16) | 0,53 | 0,64 | 0,09 | 0,556 | 0,83 | −0,11 / 0,21 |
| NRC brut (LB A 0,11) | 0,53 | 0,64 | 0,08 | 0,585 | 1 | −0,02 / 0,16 |
| **T1** imputation MFM | 0,13 | 0,40 | −0,09 | 0,483 | 0,20 | **−0,70 / 0,73** |
| **T2** + cross-view | 0,56 | 0,74 | 0,21 | 0,582 | 0,00 | −0,13 / −0,53 |
| **T3** + ranking | 0,58 | 0,76 | 0,22 | 0,579 | 0,12 | −0,08 / −0,44 |
| **T4** + texte hiérarchique | 0,54 | **0,85** | **0,37** | 0,576 | 0,50 | −0,38 / −0,35 |
| **T5b** + MLM + consistency¹ | 0,52 | 0,82 | **0,37** | 0,575 | 0,38 | −0,42 / −0,42 |
| T3 graine 7 | 0,32 | 0,63 | 0,22 | 0,596 | 0,61 | −0,10 / 0,24 |
| **T6** = T3 graines 42 + 7 | 0,52 | 0,80 | 0,30 | 0,596 | 0,51 | −0,10 / −0,12 |
| T6_all = T3 ×2 + T4 + T5b | 0,54 | 0,84 | 0,35 | 0,587 | 0,49 | −0,27 / −0,28 |

¹ T5 relancé depuis son checkpoint cross-view après correction de la consistency (voir plus bas), budget réduit
(300 / 300 / 600 pas). Corrélation T4–T5b : 0,96 (V) / 0,93 (A) : MLM et consistency changent peu de chose.
A : corr. avec l'intensité Î de M1 0,42 (la plus forte des variantes HMVAT).

Validation interne (discours mis de côté) : accord pondéré avec les préférences V / A de 0,775 / 0,664 (T2,
sans perte de ranking), 0,796 / 0,711 (T3), 0,808 / 0,782 (T4). R² cross-view des familles (T3) : L_V 0,30,
C_V 0,29, L_A 0,17, R_V / C_A / R_A ≤ 0. R² MFM (T3, masquage aléatoire) : longueur 0,59, NRC V 0,41,
NRC A 0,29, rhétorique 0,28 à 0,32.

**Lecture**

- **T1 n'est pas un score affectif.** Imputer les colonnes professeurs depuis les autres reconstruit surtout la
  longueur (corr. −0,70 / +0,73, V et A corrélés à −0,92). La MFM entraîne l'encodeur ; elle ne définit pas l'axe.
- **Le cross-view fait l'essentiel (T2)** : sans aucune paire, la valence est déjà à 0,74 de xview et 0,56 de M1.
  Le ranking (T3) ajoute peu (+0,03 vers chaque référence).
- **La valence de la vue aveugle vient surtout des moyennes GloVe** : en retirant les 4 tokens GloVe, le score V
  de T3 ne garde que 0,21 de corrélation avec le score complet (A : 0,48). Retirer la rhétorique : 0,98 ;
  20 % des features au hasard : 0,94 / 0,91.
- **Ce que T4 doit au texte** (20 000 discours, corrélation avec le score complet, V / A) : sans le texte
  0,96 / 0,77 ; sans aucune feature (texte seul) 0,38 / 0,43 ; sans GloVe 0,37 / 0,51 ; sans rhétorique
  0,98 / 0,96. La valence reste portée par les features (GloVe surtout) ; l'arousal dépend davantage du texte.
  Test zéro-shot sur EmoBank dev (texte seul, checkpoint xview de T4) : Spearman ≈ 0 (V −0,008, A 0,009), mais ce
  chemin est hors distribution sans dropout de la vue features (ajouté pour T5).
- **Le texte (T4) change surtout l'arousal**, dans deux directions opposées. Le score se rapproche de M1 (0,37,
  la plus forte corrélation avec M1 parmi tous les fichiers de l'équipe), mais aussi de NRC A (0,50 contre 0,12
  pour T3) : c'est le mimétisme annoncé en section 10. L'AUC de réactions ne bouge pas (0,576). Les deux
  critères de lecture se contredisent, comme dans CPAR V2 : seul le leaderboard peut trancher.
- **Redondance des latents.** Le R² hors échantillon de [ARO] depuis [VAL], et de [CTX] depuis les deux,
  vaut 1,00 dans toutes les variantes (rang effectif 5 à 8) : les trois tokens portent la même information, et la
  séparation n'existe que dans les têtes et les décodeurs. Les scores, eux, restent distincts
  (corr(s_V, s_A) entre −0,11 et 0,12). Les tokens spéciaux n'apportent donc pas de structure démontrée ; une
  tête partagée ferait probablement aussi bien.
- **Collapse** : non observé après la phase affect (écart-type minimal par dimension 0,52, scores d'écart-type
  0,66 à 0,75 sur la validation) ; il l'était au début (0,005), ce que le terme de variance a corrigé.
- **Valeur pour le stack** (`lbstack`, si le fichier était noté sur l'échelle `team`) : T3 ne fait passer la
  valence de 0,520 à 0,543 que si son CCC atteint 0,50 ; l'arousal passerait de 0,375 à 0,388 / 0,406 si le CCC
  A de T3 vaut 0,20 / 0,25. T4 apporte encore moins (corr. 0,85 avec xview en V).

**Stabilité entre graines (T3, graines 42 et 7, même configuration)** : corrélation de Pearson **0,56 en
valence et 0,09 en arousal** (Spearman 0,23). Chaque graine trouve un autre « consensus » d'arousal : la graine
42 suit la famille rhétorique (corr. avec R_A 0,28, L_A 0,25), la graine 7 suit NRC et la famille contextuelle
(L_A 0,47, C_A 0,41 ; corr. avec NRC A sur le test 0,61 contre 0,12). C'est le problème d'identifiabilité de la
section 10 rendu visible : les familles d'arousal sont presque décorrélées (0,05 à 0,13), il n'y a pas de facteur
commun à retrouver, et les objectifs sont satisfaits par plusieurs solutions. La valence, dont les familles
concordent (L–C 0,70), est plus stable sans l'être assez. **Aucune graine isolée ne doit être soumise** ; choisir
celle qui ressemble le plus à M1 serait une sélection sur une référence censée rester en lecture seule.

**T6 = moyenne harmonisée des deux graines de T3** (`hmvat_T6_T3seeds_20261129_1224.csv`) : V corr. xview 0,80,
M1 0,52 ; A corr. M1 0,30 (xview 0,28), AUC réactions 0,596 (xview 0,601), corr. longueur −0,12. L'ensemble se
comporte mieux que chaque graine sur les deux critères d'arousal, mais il est très corrélé à xview (0,79 en V
comme en A) : il apporte peu au stack (arousal final 0,515 → 0,517 / 0,520 si son CCC, en unités de l'ancienne
calibration, vaut 0,20 / 0,25 ; les « gains » calculés à 0,15 ou 0,30 viennent d'un poids négatif ou extrême et ne
sont pas fiables).

**T5 (MLM + consistency) : effondrement, diagnostic, correctif.** Le premier run (300/300/600 pas) était sain à
la fin de la phase cross-view (accord V 0,775, écart-type 0,63), puis s'est effondré dans la phase affect :
écart-type des scores 0,43 → 0,006 entre les pas 600 et 1 150, norme de gradient jusqu'à 114, ranking à 2·ln 2,
accord de paires ≈ 0,5. Cause : la perte de consistency divisait l'écart des deux passes par l'écart-type
*courant* des scores (détaché). Chaque pas réduit tous les scores, le suivant divise par un écart-type plus petit :
le gradient croît en 1/σ², domine tout après le clipping, et le terme de variance (λ = 0,1) ne suffit pas. La vue
« texte seul » (30 % des discours dans la passe perturbée) rend les deux passes très différentes et accélère la
dérive. Correctif : l'écart-type est plancher à la cible du terme de variance (`consistency_loss(…, floor=γ)`),
avec un test de non-régression. **T5b** repart du checkpoint cross-view sain et ne refait que la phase affect
(600 pas, `train.init_from`).

**T5b (corrigé).** Pas de nouvel effondrement : consistency ≈ 0,1, norme de gradient 1 à 2, écart-type des scores
0,73 / 0,56 sur la validation, accord de paires 0,796 / 0,752. Son arousal suit les trois familles de façon plus
équilibrée (corr. L_A 0,35, C_A 0,23, R_A 0,39) que chaque graine de T3, qui s'accrochait à une seule. Sur le
test, il ressemble à T4 (tableau ci-dessus) avec moins de mimétisme NRC en arousal (0,38 contre 0,50).

**Valeur pour le stack final** (même calcul que pour T3, gains par rapport au fichier final de l'équipe) : T5b
V +0,000 / +0,005 / +0,025 si son CCC vaut 0,40 / 0,45 / 0,50 ; A +0,001 / +0,003 si CCC (anciennes unités)
0,20 / 0,25 ; T6_all du même ordre. Les valeurs plus élevées aux extrêmes de la grille viennent de poids
négatifs ou démesurés et ne sont pas fiables.

**La branche texte n'a pas appris d'affect transférable.** Test zéro-shot sur EmoBank (phrases notées par des
humains, évaluation uniquement, jamais utilisé pour entraîner ou choisir), chemin texte seul de T5b, n = 1 000 :
Spearman **dev V −0,009, A 0,011 ; test V 0,005, A −0,013** (test lancé une seule fois, sur le candidat désigné à
l'avance). T4, sans dropout de la vue features : dev V −0,011, A 0,017. Les prédictions ne sont pas dégénérées
(924 valeurs distinctes sur 1 000, 2,3 % de tokens inconnus) ; elles ne portent simplement pas de signal. Sur nos
propres discours mis de côté, le chemin texte seul est faible en valence (écart-type 0,25 contre 0,75 pour le
chemin complet, corr. avec le score complet 0,33, avec L_V / C_V 0,13 / 0,16) ; en arousal, il suit la famille
rhétorique (R_A 0,67) et s'oppose à la famille contextuelle (C_A −0,37) : c'est surtout un détecteur
d'exclamation et de rhétorique. Après moins d'une époque sur CPU (MLM encore vers 7 nats), le Transformer de texte
de 3 couches appris de zéro ne fournit pas d'affect aligné sur des jugements humains : son apport dans T4 / T5b
vient d'indices que les professeurs mesurent déjà (point 1 de la section 10). Aucun modèle de l'équipe n'est
zéro-shot sur EmoBank (M1 y est entraîné : V 0,563 / A 0,321 est un plafond supervisé, pas une référence).

**Fichiers candidats** (échelle `team`, transformation `robust`, aucun n'est soumis) :
`hmvat_T3_s42_teamS2_20261129_1135.csv`, `hmvat_T4_s42_teamS2_20261129_1135.csv`,
`hmvat_T6_T3seeds_20261129_1224.csv`, `hmvat_T5b_s42_20261129_1318.csv`, `hmvat_T6_all_20261129_1318.csv`.
Si un créneau de soumission se libère, le seul usage informatif serait un fichier de mesure (V = V final,
A = arousal de T6_all) pour connaître son ρ ; il ne remplace pas le fichier final.

## 9. Conformité au règlement

- **GPU.** La machine a une RTX 4050 portable ; PyTorch 2.14.1 + CUDA 13.0 est installé et
  `torch.cuda.is_available()` vaut `True`. Mais l'**Art. 7 ter interdit les « GPU personnels »**. Tous les runs
  de ce document sont faits **sur CPU** (`train.device = "cpu"` par défaut). `--set train.device=cuda` reste
  possible, avec un avertissement, uniquement si les organisateurs confirment que ce GPU est autorisé.
- **tiktoken.** Seule la segmentation fixe `cl100k_base` (table de fusions BPE) est utilisée, via
  `encode_ordinary` ; aucun embedding ni poids n'est importé, tous les paramètres du modèle sont aléatoires et
  appris sur notre corpus. La table a cependant été apprise par un tiers sur ses données : **zone grise à faire
  confirmer**. Repli prêt : `--set text.backend=words` (vocabulaire de mots construit sur notre train, aucun
  artefact externe), puis `make hmvat-prepare`. Le fichier de la table est téléchargé une fois depuis le
  serveur public de tiktoken (pas de scraping), en cache dans `data/external/tiktoken` (gitignoré).
- **Données.** Vocabulaire construit sur le train uniquement ; rien n'est ajusté sur le test (prédiction et
  diagnostics seulement) ; aucune donnée externe en entraînement (M1/EmoBank sert seulement de lecture) ;
  aucun texte n'est imprimé ; aucun score n'est attribué à une personne nommée.
- En-tête LGPL sur chaque fichier (testé par `make test`).

## 10. Regard critique : ce qui a été adapté, et pourquoi

1. **Le texte peut recopier les erreurs des professeurs.** Tous les indicateurs sont des fonctions
   déterministes du texte (NRC et `en_*` sur la traduction anglaise, `native_*` sur l'original). Le principe du
   cross-view (`E[professeur | autre vue] ∝ E[cible | autre vue]` si l'erreur du professeur est indépendante de
   l'autre vue) tient pour la vue aveugle des features. Avec le texte brut, l'hypothèse est fausse : un modèle
   assez puissant peut réapprendre les recherches du lexique, erreurs comprises (c'est la limite de textlex,
   0,30). Le risque est maximal pour les discours anglais (NRC calculé sur ce même texte) et plus faible en
   français (NRC calculé sur une traduction que nous n'avons pas). T3 et T4/T5 sont comparés sur des critères
   **non utilisés dans la perte** (réactions, M1) pour voir si le texte apporte du signal ou du mimétisme.
2. **MFM et cross-view se recouvrent.** Masquer une famille et la reconstruire depuis les autres, c'est déjà
   une prédiction cross-view. Différence gardée : la MFM voit les autres familles professeurs (passe complète,
   elle entraîne l'encodeur sur toutes les colonnes) ; le cross-view est calculé sur la passe aveugle et seul
   lui façonne VAL / ARO.
3. **Indépendance des sources.** L et C partagent NRC → fusionnés. En arousal, les familles sont presque
   décorrélées : peu de paires où deux sources concordent, et un « consensus » qui peut être celui d'une seule
   famille. On ne force pas `min_sources = 2`, ce qui ne garderait presque aucune paire d'arousal (option
   disponible).
4. **Identifiabilité des niveaux.** Les paires intra-batch comparent des discours du même parlement ; le
   ranking n'identifie donc pas les écarts entre parlements. Mettre le parlement ou la longueur dans le résidu du
   décodeur à un facteur libérerait totalement ces écarts (premier smoke test : corrélation score / longueur de
   −0,66 avec le texte). Choix par défaut : seule la couverture NRC (fiabilité de la mesure) est une nuisance, et
   les batchs mélangent les longueurs (quartiles). Les niveaux suivent alors le consensus des professeurs. C'est
   une hypothèse, pas un fait (`model.nuisance` configurable).
5. **Séparation VAL / ARO / CTX : non obtenue.** Le décodeur à un facteur et le routage des décodeurs séparent
   les *scores* (corr(s_V, s_A) proche de 0), pas les *représentations* : ARO se déduit linéairement de VAL avec
   un R² de 1,00 dans toutes les variantes. Les trois tokens sont une tête partagée déguisée ; les présenter
   comme des facteurs latents distincts serait trompeur.
6. **Consistency.** Sa solution triviale est un score constant ; la variance l'empêche, à condition que la
   consistency ne soit pas normalisée par l'écart-type courant (cause de l'effondrement du premier T5, section 8).
   Les deux ont un petit λ et un poids brut (pas d'EMA).
7. **Instabilité entre graines.** En arousal, deux graines identiques à la graine près donnent des scores
   corrélés à 0,09 : l'objectif ne définit pas un axe d'arousal unique. Toute conclusion tirée d'un seul run est
   fragile ; l'ensemble (T6) est le minimum, et plus de graines seraient nécessaires.
8. **Budget.** Sur CPU, chaque variante voit moins d'une époque. Le Text Transformer de 3 couches reste
   petit et peu entraîné : n'en attendre ni la qualité d'un modèle pré-entraîné (interdit), ni un gain sûr sur
   le TF-IDF.

## Limites

- Pas d'étiquettes : les gains internes (accord de paires, R² cross-view) ne garantissent rien au leaderboard ;
  CPAR V2 a montré que l'accord de paires n'est pas un critère de sélection valide.
- L'échelle de l'arousal n'a jamais été estimée ; la calibration `team` en hérite.
- Le découpage en chunks et la pondération ne reproduisent pas forcément la construction officielle.
- Biais hérités des professeurs : lexique NRC (anglais, traduction automatique pour le français),
  dictionnaires rhétoriques, différences de longueur entre parlements (Sénat médiane 11 mots, Communes 69).
