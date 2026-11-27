# Unsupervised Scoring, Evaluation, and Task 2 Analyses

## 1. Problem Statement

In Hi!ckathon 2026, no `y_train` target file is provided: **valence** and **arousal** of
parliamentary speeches must be predicted without training labels, and **without pretrained
models** (contest rules, Art. 7). Because there is no held-out competition ground truth during
development, model design and selection rely on external public human-annotated benchmarks,
label-free construct validity checks, and an internal human annotation protocol.

All provided GloVe columns (`glove_mean_*`) are excluded by team decision as pretrained vectors.
Audience-reaction columns (`native_applause_cue`, `native_laughter_cue`,
`native_interruption_cue`, `interruption_cue_present`, `native_bracketed_stage_density`,
`native_square_bracket_density`) are excluded from model inputs so they remain an independent
external validation criterion (`src/hparis/columns.py`).

## 2. Methods

| Method | Module | Signal and Fit | Languages Covered |
|---|---|---|---|
| `nrc` | `src/hparis/lexicon.py` (`NRCBaseline`) | Provided mean NRC VAD score (`nrc_V_mean`, `nrc_A_mean`); 0.5 when no word matches. No fit. | All parliaments |
| `shrink` | `src/hparis/lexicon.py` (`NRCShrinkage`) | Empirical-Bayes shrinkage towards the parliament mean: `(n * x + k * mu) / (n + k)` with `k = sigma2 / tau2` estimated by method of moments on unlabeled train features (global fallback when `source` is absent, e.g. Italy). | All parliaments |
| `emobank` | `src/hparis/emobank.py` | TF-IDF (word 1-2 n-grams + `char_wb` 3-5 n-grams) + Ridge trained from scratch on EmoBank (~10k English sentences, 1-5 V/A human ratings). `alpha` tuned on official dev split, evaluated once on official test split, refitted on train+dev. | English (`uk_commons`, `us_congress`) |
| Word-norm lexicons | `src/hparis/benchmarks.py` (`LexiconScorer`) | Surface-form mean over human word norms (no pretrained lemmatiser): **Warriner et al. 2013** (EN, 13,915 words, 1-9 scale) and **FAN** (Monnier & Syssau 2014, FR, 1,031 words, 1-9 scale). | Warriner: EN; FAN: FR (`assemblee`, `senat`, only when >= 1 word matches) |
| `ensemble` | `src/hparis/ensemble.py`, `src/hparis/ensemble_fit.py` | Equal-weight average of z-scored available components per speech and axis (`nrc` shrinkage for all; + `emobank` and `warriner` for EN; + `fan` for FR when matched; `nrc` only for Italy), mapped back to the NRC 0-1 scale using unlabeled train statistics and clipped to `[0, 1]`. | All parliaments |

Why equal weights in `ensemble`: without contest labels, learned meta-weights cannot be tuned
without overfitting to proxy criteria, and on ParlaSent EN the equal-weight standardised average
of EmoBank and Warriner outperforms both individual scorers.

## 3. Three-Level Evaluation Framework

1. **Human-annotated benchmarks** (`src/hparis/emobank.py`, `src/hparis/benchmarks.py`,
   `src/hparis/annotation.py`, [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md)):
   - **EmoBank test split** (Buechel & Hahn 2017): out-of-sample human valence and arousal
     ratings in general English, evaluated with scale-free Spearman correlation.
   - **ParlaSent EN** (Mochtak et al. 2024): 5,200 UK Parliament sentences annotated by humans
     (3-level polarity on all 5,200 sentences; 6-level reconciled polarity on 2,600 sentences),
     used as an in-domain ordinal proxy for valence.
   - **Internal team annotation protocol**: ~300 speeches stratified by parliament x length,
     anonymised (`T0001`, ...), 2 annotators per item, inter-annotator agreement measured by
     `ICC(1,1)` and method comparison by Spearman correlation.
2. **Label-free construct validity** (`src/hparis/validity.py`):
   - **Convergent validity** (8 checks): Spearman correlations with independent English word-list
     signals (positive/negative framing, thanks, cooperation, confrontation, exclamations,
     emphasis, intensifiers).
   - **External criterion** (1 check): ROC-AUC of arousal for detecting speeches with excluded
     audience-reaction cues.
   - **Discriminant validity** (3 checks): valence vs arousal (`|rho| < 0.5`) and each score vs
     `log_n_words` (`|rho| < 0.3`), plus per-parliament mean/std summaries.
3. **Operational and compliance checks** (`tests/`):
   - Unit tests on synthetic in-memory data across all modules, guard-rail test
     `tests/test_no_pretrained.py`, and CPU inference runtime profiling on both the 10,000-row
     sample and the full 372,812-row test set.

## 4. Measured Results

All numbers below are measured by the team without using contest labels:

| Benchmark / Check | Scorer | Metric | Measured Result |
|---|---|---|---|
| EmoBank official test split | EmoBank TF-IDF + Ridge | Spearman (valence / arousal) | **0.55** / **0.31** |
| ParlaSent EN (5,200 UK sentences) | EmoBank TF-IDF + Ridge | Spearman valence (3 levels / 6 levels, n=2,600) | **0.42** / **0.49** |
| ParlaSent EN (5,200 UK sentences) | Warriner lexicon | Spearman valence (3 levels / 6 levels, n=2,600) | **0.35** / **0.44** |
| ParlaSent EN (5,200 UK sentences) | Standardised mean (EmoBank + Warriner) | Spearman valence (3 levels / 6 levels, n=2,600) | **0.46** / **0.55** |
| French speeches coverage | FAN lexicon (1,031 FR words) | Share of words covered | **3.5%** |
| Label-free validity (10,000-speech sample) | Final `ensemble` | Checks passed | **11 / 12** |
| Convergent signal (10,000-speech sample) | Final `ensemble` | Spearman(valence, thanks) | **0.23** |
| CPU inference speed (10,000 rows) | Final `ensemble` | Wall-clock time | **~3 s** |
| CPU inference speed (full test, 372,812 rows) | Final `ensemble` | Wall-clock time | **215 s** |

## 5. Task 2 Analyses

### 5.1 Cross-Parliament Comparison (`src/hparis/compare.py`)

Raw parliament averages confound substantive differences with speech length (`log_n_words`) and
lexicon coverage (`nrc_word_coverage`). We regress each ensemble score on both controls across
all parliaments jointly and add back the grand mean to keep scores on the 0-1 scale.

| Parliament | Adjusted Mean Valence | Comparability Note |
|---|---|---|
| Senat | **0.530** | NRC shrinkage + FAN (when matched) |
| Assemblee | **0.544** | NRC shrinkage + FAN (when matched) |
| UK Commons | **0.563** | NRC shrinkage + EmoBank + Warriner |
| Italy (`italia`) | **0.567** | NRC component only (less comparable) |
| US Congress | **0.570** | NRC shrinkage + EmoBank + Warriner |

### 5.2 Thematic Trends and Excess Emotion (`src/hparis/themes.py`)

Using the provided 10-theme multilingual dictionary (FR / EN / IT, whole-word case-insensitive
matching, polysemous terms excluded), roughly **20%** of speeches touch at least one theme.
**Excess emotion** is defined as the OLS residual after removing theme and parliament fixed
effects, isolating changes over time beyond what topic and chamber baseline explain:

- Excess arousal increases the most for **Immigration & asile** (**+0.013** per decade), followed
  by **Europe & souverainete**.
- Excess valence for **Immigration & asile** decreases over time.

All Task 2 findings are strictly descriptive and correlational; no causal claim is made and no
individual speaker is named.

## 6. Limitations and Biases

- **Language asymmetry**: English parliaments (UK, US) combine three independent signals (NRC
  shrinkage, EmoBank TF-IDF+Ridge, Warriner), French parliaments combine NRC shrinkage with
  low-coverage FAN, and Italy relies on NRC shrinkage alone. Cross-country levels remain partly
  affected by component availability.
- **Translation artefacts**: NRC VAD features on French and Italian speeches are derived through
  English translation, which can attenuate nuances, idioms, and rhetorical intensity.
- **Lexicon coverage**: Without a pretrained lemmatiser, raw-text lexicons match exact surface
  forms only; FAN covers just **3.5%** of words in French speeches, and short speeches often have
  very few NRC hits (mitigated but not eliminated by empirical-Bayes shrinkage).
- **ParlaSent measures polarity, not arousal**: ParlaSent EN validates valence ranking in the
  parliamentary domain, whereas arousal is only evaluated on general-domain EmoBank (Spearman
  0.31) and label-free proxy checks (exclamation/emphasis signals and audience reactions).
- **Correlation, not causation**: Length/coverage adjustments and theme fixed-effect residuals
  describe statistical associations in the corpus and cannot establish causal mechanisms behind
  parliamentary tone shifts.

## 7. Commands

```bash
export PYTHONPATH=src                                         # or: pip install -e .
python -m hparis.unsup_fit                                    # fit NRC shrinkage on train
python -m hparis.emobank train                                # train EmoBank TF-IDF + Ridge
python -m hparis.benchmarks parlasent                         # ParlaSent EN valence benchmark
python -m hparis.benchmarks emobank                           # Warriner on EmoBank test
python -m hparis.benchmarks french --name sample_x_test       # FAN coverage on FR speeches
python -m hparis.ensemble_fit                                 # fit & save self-contained ensemble
python -m hparis.validity --method ensemble --name sample_x_test
python -m hparis.unsup_predict --method ensemble --nrows 10000
python -m hparis.unsup_predict --method ensemble              # full test -> submissions/
python -m hparis.annotation make-batch --n 300 --annotators 6
python -m hparis.annotation score                             # once sheets are filled
python -m hparis.themes --per-source 20000                    # Task 2 theme aggregates
python -m hparis.compare --per-source 20000                   # Task 2 parliament comparison
pytest                                                        # run all unit & guard-rail tests
```

## 8. Contest-Rules Compliance Check

| Contest Rule (Article) | Status | Implementation Detail |
|---|---|---|
| No pretrained models (Art. 7) | Compliant | Only provided NRC features, public human-annotated word norms/sentences, and TF-IDF + Ridge trained from scratch; GloVe excluded (`columns.py`); enforced by `tests/test_no_pretrained.py`. |
| Python only (Art. 7) | Compliant | All pipeline, evaluation, and analysis modules are pure Python. |
| Do not rebuild test targets from sources (Art. 7 bis) | Compliant | Predictions use only provided features, EmoBank, and word norms; no external parliamentary target reconstruction. |
| No conclusions about named individuals (Art. 7 bis) | Compliant | Annotation items are anonymised (`T0001`, ...); Task 2 analyses aggregate by parliament, theme, and year only, never naming any individual. |
| Licence header (Art. 10) | Compliant | Every new `.py` file starts with the exact 4-line LGPL-3.0-or-later and HI!CKATHON contest header. |
| Data privacy and confidentiality (Art. 7 bis, Art. 13) | Compliant | Raw datasets, external resources, annotation sheets, and submissions are gitignored; the annotation guide forbids pasting texts into external tools and requires deletion after the contest. |
