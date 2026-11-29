# Task 2 — Contextual decomposition of parliamentary emotionality

*29/11 · code: [src/hparis/task2/](../src/hparis/task2/), [scripts/task2_topics.py](../scripts/task2_topics.py),
[scripts/task2_emotion.py](../scripts/task2_emotion.py), [scripts/task2_robustness.py](../scripts/task2_robustness.py),
report scripts `scripts/task2_phase*_report.py` · tests: [tests/test_task2.py](../tests/test_task2.py) ·
figures: [reports/task2/fig/](../reports/task2/fig/) · numbers: `reports/task2/*.json`*

**Question.** How far is the emotionality of a parliamentary speech associated with its topic, its
institution, its period and its own characteristics? Is a change over time a change of *agenda*
(people talk about other things) or a change *within topics* (the same things said with more
intensity)?

**Ground rules.** No emotion model is trained, modified or re-run: the Task 1 prediction files are a
swappable measuring instrument ([instruments.py](../src/hparis/task2/instruments.py), one line per
file). The unit is the speech: there is no speaker id and no individual analysis. Only light models
are fitted (K-means, NMF, ridge on one-hot groups), all from scratch. Personal names are masked in
every excerpt and removed from topic vocabularies.

```bash
make task2          # = the commands below, ~25 min on a laptop CPU
PYTHONPATH=src python scripts/task2_topics.py compare     # method comparison (samples)
PYTHONPATH=src python scripts/task2_topics.py fit         # K = 10 global + 10 local topics per parliament
PYTHONPATH=src python scripts/task2_phase1_report.py
PYTHONPATH=src python scripts/task2_emotion.py --instrument final          # phases 2-3
PYTHONPATH=src python scripts/task2_phase23_report.py --instrument final
PYTHONPATH=src python scripts/task2_emotion.py --instrument m1_affect --no-figures   # etc.
PYTHONPATH=src python scripts/task2_robustness.py                          # phase 4
```

## Phase 0 — data and instruments

| Item | Finding | Consequence |
|---|---|---|
| Speeches with predictions | the **372,812 test speeches** (93,203 per parliament) have scores from 5 existing files; the 869,896 train speeches have none | analyse the test set. The official split is random and stratified by parliament × year, so it is a representative 30 % sample. Nothing is re-run on train |
| Coverage | Assemblée 2007-06 → 2024-06, Sénat 1996 → 2026-06, Commons 1988 → 2019, Congress 1994 → 2024; 1.3k-8.3k speeches per parliament-year | within-parliament trends on each full span; cross-parliament comparisons on the **common window 2007-2019** |
| Italia, Germany | Italia has no prediction and is out of domain (adversarial AUC 1.00); Germany is absent | excluded |
| Length | median 18 / 15 words (Assemblée / Sénat) vs 68 / 38 (Commons / Congress); < 6 words: 18.3 % / 19.1 % / 5.3 % / 1.6 % | length is a context factor ("format"); interjections are their own category |
| Repeated formulas | 10.9 % / 15.7 % / 3.8 % / 0.4 % of speeches; « Très bien » alone = 8,187 copies | identical texts have identical scores: folds grouped by text, de-duplicated check |
| Score levels by parliament | means almost equal (final: V 0.486-0.498, A 0.504-0.515) | **levels are not comparable across parliaments**: the French scores come from a bridge rescaled against English, and the ranking models only compare speeches *within* a parliament. Instruments even disagree on the sign (arousal FR > EN for m1, EN > FR for xview / textlex). We compare parliaments through within-parliament standard units (z) and structures, never raw levels |
| Score vs length | ≤ 5 words: V 0.541, A 0.565 vs 0.48-0.52 for longer speeches | length must be controlled before calling a speech "unusual" |
| Instrument validity | leaderboard CCC of the rankings: V 0.52, A ≈ 0.38 (final), so a correlation of about 0.5 with the hidden labels | individual scores are noisy; conclusions rest on aggregates of thousands of speeches |
| Instrument agreement (Spearman with final, within parliament) | valence 0.70-0.94; arousal 0.40-0.87; m1 vs xview: V 0.55, **A 0.25** | arousal conclusions must be checked across instruments (phase 4) |
| V-A correlation | 0.32 / 0.42 in French, 0.06 / 0.07 in English | the instrument behaves differently by language: another reason not to compare levels |

Instruments ([instruments.py](../src/hparis/task2/instruments.py)): `final` (team final file, stack of the
others), `m1_affect` (EmoBank-anchored transfer), `rank_xview` (pairwise ranking MLP), `textlex`
(learned lexicon), `hmvat_T4` (Transformer from scratch, not scored on the leaderboard).

## Phase 1 — global and local topics (K = 10)

**Method comparison (K = 10, `reports/task2/phase1_method_comparison.json`).**

| Global candidate (balanced 10k per parliament) | Language separation ↓ | Length η² ↓ | Stability (ARI, 3 seeds) |
|---|---|---|---|
| TF-IDF (pooled FR+EN) + SVD + K-means | 0.85 | 0.47 | – |
| LDA (pooled FR+EN) | 0.99 | 0.33 | – |
| GloVe means + K-means | 0.38 | 0.42 | 0.69 |
| **GloVe, first direction removed + K-means (kept)** | **0.35** | **0.21** | **0.69** |
| GloVe, two directions removed | 0.35 | 0.10 | 0.65 |

Lexical models on the original texts split French from English before any topic. The provided
GloVe means were computed on an English translation of every speech: they are the only
cross-lingual view in the package. Removing the first direction ("all-but-the-top") halves the
length signal at no cost in stability. The fit uses 25k speeches per parliament, so the Congress or
the Commons cannot dominate the topics.

| Local candidate (15k speeches ≥ 15 words) | NPMI coherence ↑ | Diversity ↑ | Stability ↑ | Time |
|---|---|---|---|---|
| **NMF (kept)** | best in 4/4 parliaments (0.14-0.31) | 0.85-0.95 | 0.85-0.95 | < 1 s |
| LDA | 0.13-0.24 | 0.78-0.88 | 0.58-0.61 | ~40 s |
| TF-IDF + SVD + K-means | 0.11-0.24 | 0.75-0.83 | 0.77-0.88 | ~1 s |

Local topics: TF-IDF in the parliament's language (proper nouns removed: 990-2,138 tokens written with a
capital in > 85 % of uses), NMF, dominant topic per speech.

**What the topics are.** At K = 10, the main axis of parliamentary speech is its *function*, not its
policy domain ([fig](../reports/task2/fig/p1_topic_prevalence.png)): procedure (votes, legislative
drafting, institutional business), interpersonal exchanges, debate management, and a few content
clusters (policy measures and services, policy argument, society / education / tributes). Two
clusters are lexical rather than thematic: *Figures* (numbers: budget sums, but also minutes of floor
time yielded in Congress) and *Names, places & industry* (proper nouns). Short interjections (< 6
words) form an 11th category. The organisers' 10 themes match 27-43 % of speeches and all
concentrate in the content clusters (lift 2-3.5 on *Policy measures & services*), so we use them as
the policy-domain lens next to the GloVe topics.

**Findings.**
- **Institutional styles differ more than agendas.** Procedure dominates in France (drafting 12-18 %,
  short interjections 18-19 %); the Commons spend 15 % on debate management; Congress has 18 % of
  floor procedure, 20 % of *Figures* (time yielding) and 13 % of tributes.
- **Assemblée and Sénat have nearly the same mix** (Jensen-Shannon divergence 0.025, vs 0.12-0.26
  for every other pair). Over 2007-2019 the French chambers moved *away* from the Commons (JSD
  +0.05 per decade): no convergence of agendas.
- **Agenda drift within a parliament is small, except in Congress** (JSD first vs last 4 years
  0.062; tributes +21.6 points, time-yielding *Figures* -8.9) and the Sénat (0.032; policy measures
  +10.9 points, legislative drafting -4.8). Assemblée and Commons are stable (≤ 0.009).
- Local topics are mostly specialisations of global ones ([fig](../reports/task2/fig/p1_local_global.png)):
  each parliament has one large "substantive debate" topic (34-48 % of its speeches) and many
  procedural sub-topics specific to its rules (Sénat *Putting to the vote* → 89 % *Votes & floor
  procedure*; Congress *Quorum calls* → 69 %).

## Phase 2 — emotionality by topic, parliament and time (instrument `final`)

All comparisons use **within-parliament standard units** (z: the speech's score minus its
parliament's mean, divided by its parliament's SD), because levels are not comparable across
parliaments (phase 0). Numbers: `reports/task2/results_final.json`.

### 2.1 Which kinds of speech are emotional? ([fig](../reports/task2/fig/p2_topic_map.png))

| Topic (share) | Valence z | Arousal z | Arousal top-10 % share |
|---|---|---|---|
| Legislative drafting (9.0 %) | −0.44 | **−0.73** | 0.5 % |
| Institutional business (9.4 %) | −0.03 | −0.58 | 2.1 % |
| Votes & floor procedure (9.7 %) | −0.30 | −0.35 | 1.2 % |
| Policy measures & services (12.0 %) | +0.01 | −0.29 | 2.3 % |
| Policy argument (6.5 %) | −0.38 | +0.15 | 7.2 % |
| Society, education & tributes (7.9 %) | +0.31 | +0.31 | 14.5 % |
| Interpersonal exchanges (15.0 %) | +0.07 | **+0.55** | 20.2 % |
| Short interjections (11.1 %) | +0.60 | +0.56 (−0.16 to +1.26 across parliaments) | 32.7 % |

- **Arousal follows the speech act**: direct exchanges between members, tributes and interjections
  are activated; drafting and institutional business are calm. The hierarchy is the same in both
  French chambers (Spearman of topic means 0.99) and in both English-speaking ones (0.92); it is
  weaker across languages (0.52-0.62), partly because the instrument scores French through a bridge.
- **Arousal ≠ negativity.** With the organisers' policy themes (`results_final_dict.json`),
  *Immigration & asylum* has the most negative valence (−0.39 z) but an average arousal (+0.01),
  while *International & defence* is the most activated theme (+0.28 z, 18 % of its speeches in the
  top arousal decile). *Pensions & social* and *Economy & employment* are the least negative.
- **Heterogeneity**: valence spreads most within tributes (SD 1.19 z) and interjections (1.47), least
  within drafting (0.65): procedural speech is emotionally uniform, ceremonial speech is not.

### 2.2 How much does context explain? ([fig](../reports/task2/fig/p2_shapley_r2.png))

Ridge additive model on one-hot groups (global topic, local topic, parliament, year, format =
language × 11 length bins × formula flag; interactions topic × parliament, parliament × year,
topic × 5-year period penalised with λ chosen out of fold). R² is **pooled out-of-fold over 5 folds
grouped by text** (one fold can hold the 8,187 copies of « Très bien », which made a single
hold-out fold misleading). Group Shapley values give an order-free attribution.

| | Valence | Arousal |
|---|---|---|
| R² main effects / + interactions (out of fold) | 0.148 / 0.163 | 0.295 / 0.303 |
| Shapley: global topic | 5.7 pts | **15.4 pts** |
| Shapley: local topic | 4.3 | 13.0 |
| Shapley: format (length, formula) | 4.6 | 0.3 (4.5 de-duplicated) |
| Shapley: parliament | 0.1 | 0.1 |
| Shapley: year | 0.1 | 0.7 |
| Organisers' themes instead of global topics | 1.0 | 0.9 |

- **What kind of speech it is explains far more than where or when**: topics carry 10 (V) and 28
  (A) points of R², year and parliament less than 1 point each. Interactions add ≤ 1.5 points.
- **Policy domains explain almost nothing** (< 1 point with the organisers' themes): two speeches on
  immigration differ much more by their function (question, rebuttal, amendment) than two speeches
  of the same function differ by policy domain.
- 70 % of predicted arousal and 84 % of predicted valence remain unexplained by observable
  context. This residual mixes rhetoric, unobserved context and instrument error (CCC ≈ 0.5).
- Not causal: R² measures association with the instrument's scores, attenuated by its noise.

### 2.3 Is parliament becoming more emotional? Agenda vs intensity ([fig](../reports/task2/fig/p2_shift_share.png), [fig](../reports/task2/fig/p2_constant_mix_arousal.png))

Symmetric (Bennet) shift-share: Δ mean = Σ (s₁ − s₀)(m₀ + m₁)/2 [agenda composition] +
Σ (m₁ − m₀)(s₀ + s₁)/2 [within-topic]; exact, no reference period; 95 % CIs from 200 bootstrap
resamples of speeches. First vs last 4 covered years of each parliament (SD units):

| Arousal | Total | Agenda composition | Within-topic |
|---|---|---|---|
| UK Commons 1988-91 → 2016-19 | **+0.43** [0.40, 0.46] | +0.06 [0.06, 0.07] | **+0.36** [0.34, 0.39] |
| US Congress 1994-97 → 2021-24 | **+0.29** [0.26, 0.32] | +0.07 [0.05, 0.08] | **+0.22** [0.20, 0.25] |
| Assemblée 2007-10 → 2021-24 | +0.04 [0.02, 0.06] | −0.07 [−0.08, −0.05] | +0.10 [0.08, 0.11] |
| Sénat 1996-99 → 2022-25 | −0.08 [−0.11, −0.05] | −0.10 [−0.11, −0.07] | +0.01 [−0.01, 0.03] |

| Valence | Total | Agenda composition | Within-topic |
|---|---|---|---|
| UK Commons | +0.15 [0.12, 0.17] | +0.01 | +0.13 [0.11, 0.16] |
| US Congress | +0.08 [0.05, 0.12] | **+0.11** [0.10, 0.13] | −0.03 [−0.06, −0.00] |
| Assemblée | +0.01 (n.s.) | −0.04 | +0.05 [0.04, 0.07] |
| Sénat | +0.01 (n.s.) | −0.00 | +0.01 (n.s.) |

- **Westminster and Congress became more activated at constant topic**: 85 % (UK) and 76 % (US) of
  the arousal rise is within topics. It is spread over all topics (UK: all 10 topic slopes positive,
  +0.04 to +0.21 SD per decade; US: 9 of 10). Same result with topic × length cells (UK within +0.37,
  US +0.24) and with the organisers' themes (UK +0.44 of +0.43; US +0.23 of +0.29).
- **The French Sénat's apparent calming is an agenda effect**: −0.10 composition, no within-topic
  change. Short interjections (among the most activated categories) fell from 20-25 % of speeches
  (1996-2014, peak 2012) to 13-16 % (2018-2026). Whether senators interject less or the official
  record transcribes fewer interjections cannot be told from the data.
- **The flat Assemblée hides two opposite movements**: +0.10 within topics, −0.07 from its agenda
  (fewer interjections, more policy argument).
- **Congress sounds more positive only because it pays more tributes**: the valence rise is 100 %
  composition (tributes +21.6 points of share), within-topic valence slightly fell.
- Constant-mix index (topic shares frozen at the parliament's pooled mix): arousal +0.12 SD per
  decade (UK), +0.08 (US), +0.07 (Assemblée), 0.00 (Sénat).
- Trajectories: over 2007-2019, the constant-mix arousal series of UK and US correlate (0.53), as do
  the two French chambers (0.40); UK and Sénat move in opposite directions (−0.66).

## Phase 3 — speech-level decomposition and Contextual Emotional Deviation (CED)

**Model.** For each axis, score = baseline + global topic + local topic + parliament + year + format
+ topic × parliament + parliament × year + topic × period + CED.
- Each term is a ridge-estimated effect on one-hot groups, **centred to mean 0** over the fitting
  data, so the baseline is the average speech and the terms plus the baseline rebuild the expected
  score exactly (no double counting: all groups are estimated jointly).
- Local topics are nested in parliaments and penalised, so they only carry what the global topic and
  the parliament do not already explain. Interactions are penalised too, with λ chosen out of fold.
- **Out-of-sample expectation**: 5 folds grouped by text. Each speech's expected score and its
  components come from the model fitted on the other folds, so no speech (and no copy of it)
  contributes to its own reference. CED = score − expected.
- Standardised CED = CED / SD of CED in its parliament × global topic × length tercile cell.

**Results** (`results_final.json`, `phase4_robustness.json` › `extra_final`;
[waterfalls](../reports/task2/fig/p3_waterfalls.png), [extremes over time](../reports/task2/fig/p3_ced_extremes_time.png)).

| | Assemblée | Sénat | Commons | Congress |
|---|---|---|---|---|
| CED SD / score SD, arousal | 0.79 | 0.78 | **0.95** | 0.83 |
| CED SD / score SD, valence | 0.93 | 0.89 | 0.94 | 0.90 |
| Trend of mean \|CED\| (arousal, per decade) | −0.0013 ± 0.0005 | −0.0020 ± 0.0003 | +0.0003 ± 0.0002 | −0.0005 ± 0.0002 |

- Context explains least of the Commons' arousal (the highest residual share in 4 of 5 instruments).
- **Residual variability did not grow**: the rise of arousal in the Commons and Congress is a shift of
  whole distributions within topics, not a growing tail of extreme speeches. 1.6 % (A) and 1.7 % (V)
  of speeches have |standardised CED| > 2.5; mean |CED| shows no upward trend for arousal. For
  valence it grows slightly in the Commons (+0.0024 per decade, about 3 % of the CED SD) and
  Congress (+0.0015), and falls in the Sénat (−0.0021).
- **Raw and contextual readings select different speeches**: half (49 %) of the top 5 % raw-arousal
  speeches are not in the top 5 % CED. The raw top 5 % is 42 % interjections and 29 % exchanges; the
  CED top 5 % is spread out (16 % interjections, 14 % exchanges, 10 % policy measures, 10 % names /
  places). 17 % of the CED top 5 % have a raw arousal between the 25th and 75th percentiles.
- **No strong episode-specific surge**: of 215 topic × parliament × 5-year cells (n ≥ 300, without
  interjections), 19 depart significantly from the additive model (Bonferroni 1 %), all by ≤ 0.18 SD
  (largest: Congress *Policy argument* −0.18 in 1995-99, +0.17 in 2015-19). The three-way interaction
  is not needed to describe the data.
- Examples (masked excerpts in `reports/task2/phase3_examples.md`): a 10-word Sénat exchange at the
  91st arousal percentile with CED +0.01 (its context predicts it); an Assemblée speech at the 65th
  percentile with CED +0.05 (standardised +2.3: its topic predicts a calmer speech); a Commons speech
  at the 99th percentile with CED +0.19 (unusual even for its context); a Sénat speech at the 32nd
  percentile with CED −0.06 (unusually calm for an exchange).

## Phase 4 — validation

### 4.1 Swapping the instrument (no retraining)

| Arousal | final | m1_affect | rank_xview | textlex | hmvat_T4 |
|---|---|---|---|---|---|
| leaderboard CCC of the ranking | 0.38 | 0.34 | 0.23 | 0.16 | – |
| topic ranking vs final (Spearman) | 1 | 0.91 | 0.65 | 0.18 | 0.85 |
| Shapley R²: topics (global + local) | 28.4 | 26.2 | 16.3 | 31.7 | 28.2 |
| Shapley R²: parliament / year | 0.1 / 0.7 | 0.7 / 0.7 | 1.0 / 0.3 | 1.1 / 0.2 | 0.0 / 0.2 |
| within-topic change, Commons | +0.36 | +0.30 | +0.30 | +0.37 | +0.27 |
| within-topic change, Congress | +0.22 | +0.20 | +0.23 | −0.10 | +0.14 |
| within-topic change, Assemblée | +0.10 | +0.07 | +0.14 | +0.04 | +0.08 |
| within-topic change, Sénat | +0.01 | −0.04 | +0.02 | +0.05 | +0.03 |
| agenda effect, Sénat | −0.10 | −0.15 | +0.01 | +0.04 | −0.09 |

| Valence | final | m1_affect | rank_xview | textlex | hmvat_T4 |
|---|---|---|---|---|---|
| leaderboard CCC | 0.52 | 0.43 | 0.49 | 0.30 | – |
| topic ranking vs final | 1 | 0.88 | 0.98 | 0.96 | 0.83 |
| Congress: agenda / within | +0.11 / −0.03 | +0.16 / −0.03 | +0.07 / −0.03 | +0.04 / −0.13 | −0.04 / −0.09 |
| Commons: within | +0.13 | +0.15 | +0.10 | +0.12 | +0.14 |

- **Robust**: topics dominate, parliament and year do not (5/5); within-topic rise of arousal in the
  Commons (5/5) and the Assemblée (5/5), in Congress for the 4 instruments with a leaderboard
  arousal CCC ≥ 0.23 or no score (textlex, the weakest, disagrees); within-topic valence rise in the
  Commons (5/5) and fall in Congress (5/5).
- **Not robust**: the sign of the Sénat's raw arousal trend (it depends on how each model scores
  short interjections); the Congress agenda effect on valence (4/5).
- **Breaks** (best hinge in the constant-mix arousal series, ΔBIC vs a line): Assemblée flat, then
  rising from 2015-2019 (4/5 instruments, ΔBIC −8 to −15; e.g. final: −0.04 → +0.23 SD per decade
  after 2017); Sénat rising then falling around 2010 (3/5); Commons accelerating around 2007-2008
  (final, m1: ΔBIC −29 / −32; not in the others); Congress flattening after 2007-2009 (final, m1).
  The data place these breaks; matching them to legislatures or events would need further evidence.
- **Speech-level CED is less stable than aggregates**: correlation of standardised arousal CED with
  final 0.87 (m1), 0.61 (xview), 0.53 (textlex), 0.56 (hmvat); overlap of the top 1 %: 56 %, 28 %,
  17 %, 28 % (valence: 55-65 % for m1 / xview). A flagged speech must be shown with its
  model agreement and never treated as a verdict.

### 4.2 Statistical robustness (final, arousal within-topic change, SD units)

| Variant | Commons | Congress | Assemblée | Sénat |
|---|---|---|---|---|
| main (GloVe K = 10, first / last 4 years) | +0.36 | +0.22 | +0.10 | +0.01 |
| GloVe without direction removal / 2 directions / other seed | +0.39 / +0.37 / +0.36 | +0.29 / +0.20 / +0.23 | +0.12 / +0.08 / +0.10 | +0.07 / −0.06 / +0.02 |
| organisers' 10 themes | +0.44 | +0.23 | +0.05 | −0.07 |
| topic × length cells | +0.37 | +0.24 | +0.12 | 0.00 |
| windows of 3 / 6 years | +0.37 / +0.35 | +0.21 / +0.21 | +0.13 / +0.07 | 0.00 / +0.03 |
| without interjections and formulas | +0.37 | +0.23 | +0.08 | +0.07 |
| without speeches > 300 words | +0.36 | +0.22 | +0.10 | +0.01 |
| scores winsorised at 1 % | +0.35 | +0.22 | +0.10 | +0.02 |

Bootstrap 95 % CIs (200 resamples) are in phase 2. Parliaments are balanced by design (25 % each) and
topics are fitted on a balanced sample. De-duplicated R² (one vote per distinct text): arousal 0.30
(same), valence 0.11 (format matters less once formulas count once).

### 4.3 Biases and limits
- **Language**: French scores go through a bridge trained on English; V-A correlation differs (0.3-0.4
  FR vs 0.06 EN); topic rankings agree less across languages (0.52-0.62) than within (0.92-0.99).
  Only within-parliament comparisons are made.
- **Institutions**: procedure is a large, institution-specific share of speech (French drafting,
  Congress floor procedure). Differences in emotionality reflect rules and record-keeping, not
  democratic quality; an emotional speech is not a worse speech.
- **Time coverage**: Commons stop in 2019, Assemblée start in 2007; first / last windows differ by
  parliament (hence the common 2007-2019 window). Transcription conventions may change over time
  (e.g. how interjections are recorded), which no model can separate from behaviour.
- **Instrument**: correlation ≈ 0.5 with the hidden labels; arousal models disagree strongly (m1 vs
  xview 0.25). R² values are attenuated and only describe the instrument's scores.
- **Topics**: GloVe means come from an English translation; two clusters are lexical (numbers,
  proper nouns); K = 10 favours speech function over policy domain, which the organisers' themes
  complement (27-43 % coverage).
- **Length and duplicates**: very short speeches get extreme scores; length is a model term, and
  8,187 identical « Très bien » share one score (folds grouped by text, de-duplicated checks).

### 4.4 Frugality
No inference was run: the six analyses reuse prediction files already computed for Task 1. The only
semantic view is the provided GloVe columns. Topics are fitted on 25k (global) and 40k (local) speeches
per parliament, then applied by projection. The context model is a ridge solved by normal equations
on ~420 one-hot columns (about 1 s per fit). Data are cached once (`data/processed/task2/`). The whole
pipeline, including 6 instrument runs, 2 × 310 Shapley fits for the main one and the robustness
checks, takes about 25 minutes on a laptop CPU, with no GPU.

## Phase 5 — what we learned

**F1. Emotion follows the kind of speech, not the policy domain.**
- *Question / hypothesis*: are emotional differences mainly about topics, institutions or periods?
- *Method*: group Shapley attribution of pooled out-of-fold R² (ridge additive model, folds grouped
  by text).
- *Result*: topics explain 28 % of arousal (global 15.4 + local 13.0 points) and 10 % of valence;
  parliament and year < 1 point; the organisers' policy themes < 1 point. Drafting −0.73 SD,
  exchanges +0.55 SD. Same ranking in both French chambers (0.99) and both English-speaking ones (0.92).
- *Robustness*: topics dominate in 5/5 instruments (16-32 points).
- *Interpretation*: arousal measures the register of a speech (confrontation, ceremony, procedure)
  more than its subject. Immigration is the most negative theme but not the most activated.
- *Societal value*: emotion rankings of "topics" mostly reflect who speaks how; comparisons must
  hold the kind of speech constant. *Limit*: K = 10 favours function; predicted scores.

**F2. Westminster and Congress became more activated at constant topic.**
- *Question / hypothesis*: is the rise in arousal an agenda effect?
- *Method*: symmetric shift-share with bootstrap CIs; constant-mix index; five instruments; eight
  sample and topic variants.
- *Result*: Commons +0.43 SD (1988-91 → 2016-19), within-topic +0.36 [0.34, 0.39], agenda +0.06;
  Congress +0.29, within +0.22 [0.20, 0.25]. All 10 topics rise in the Commons.
- *Robustness*: Commons 5/5 instruments, +0.27 to +0.37; Congress 4/5; all topic and sample variants.
  The residual dispersion did not grow: a shift of the whole distribution, not more extreme outliers.
- *Interpretation and value*: the "heated debate" narrative is supported for these two parliaments, on
  the same topics, not because they talk about more divisive subjects. *Limits*: possible drift in
  transcription and language over 30 years; no causal claim.

**F3. Raw trends mislead in both directions.**
- *Result*: Assemblée total +0.04 but within-topic +0.10 (5/5 instruments, mainly since 2017) and
  agenda −0.07; Sénat within-topic |Δ| ≤ 0.05 for all instruments, raw moves driven by interjections
  (21 % → 14 % of speeches); Congress valence +0.08 raw = +0.11 agenda (tributes 7 % → 24 %) and
  −0.03 within (within negative 5/5).
- *Value*: an observatory must show both curves, raw and constant-mix, or it will report calm where
  tone hardens and warmth where only ceremonies increased. *Limit*: the Sénat's raw sign is
  instrument-dependent.

**F4. Context changes which speeches stand out.** Half of the most activated speeches are ordinary for
their context; the CED top 5 % brings in substantive policy speeches. Individual CEDs are only
moderately stable across instruments (top-1 % overlap 17-56 %): useful to select speeches to read,
not to judge them.
