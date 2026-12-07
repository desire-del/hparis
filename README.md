# Emotion in parliamentary speech, without training labels

[![CI](https://github.com/desire-del/hparis/actions/workflows/ci.yml/badge.svg)](https://github.com/desire-del/hparis/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: LGPL v3](https://img.shields.io/badge/license-LGPL--3.0-green)](COPYING.LESSER)
[![Write-up](https://img.shields.io/badge/write--up-read%20the%20project%20page-orange)](https://desire-del.github.io/projects/hickathon-2026/)

Our team's code for the **Hi!ckathon 2026** (Hi! PARIS, theme *AI & Democracy*, 27–29 November 2026).
The task was to predict the **valence** (negative to positive) and **arousal** (calm to activated) of
about 1.2 million speeches from four parliaments: the Assemblée nationale, the Sénat, the UK House of
Commons and the US Congress. The catch was that **no training labels were provided**. The rules also banned
pretrained models, AutoML and paid APIs. Our answer was to learn what emotion looks like from public
datasets rated by humans, entirely from scratch and on CPU, and then carry it over to the
competition's speeches, in English first and then in French.

**Full write-up, with the method, the figures and the lessons learned:
[desire-del.github.io/projects/hickathon-2026](https://desire-del.github.io/projects/hickathon-2026/)**

## Highlights

- **No pretrained model, no labels from the task.** The word vectors are learned from the speeches
  themselves (PPMI + SVD). Emotion comes from public human ratings: EmoBank, SemEval-2018 V-reg, and two
  political corpora, Cochrane et al. (2022) and Gennaro & Ash (2022).
- **Validated on human judgments of political text.** After adaptation to political speech, the teacher
  reaches a Spearman correlation of **0.73 for valence** and **0.38 for arousal** on Cochrane et al.'s
  rated parliamentary sentences (5 speaker-grouped folds). It picks the more emotional sentence in
  **85 %** of Gennaro & Ash's human pairwise judgments. Its loss on general English text stays within
  0.01 of Pearson correlation.
- **Cross-lingual by design.** English speeches are scored sentence by sentence. French speeches get
  their scores through a learned bridge that only uses features which mean the same thing in both languages.
- **Fast and reproducible.** The final model is a single checkpoint that scores 10,000 speeches in
  about 10 seconds on a CPU, without network access. Unit tests and lint run in CI on synthetic data.

## How it works

![v7 architecture: an English teacher trained on human ratings, sentence-level scoring in English, a bridge to French, and a fixed per-language blend](assets/v7-architecture.svg)

1. **English teacher, trained from scratch.** We learn word vectors with PPMI + SVD on the
   competition speeches and EmoBank, then turn sentences into vectors with SIF weighting. One head per axis
   combines a Ridge model and a small MLP (0.85 × Ridge + 0.15 × MLP). They are trained on EmoBank and SemEval,
   then adapted to political language with Cochrane et al. and Gennaro & Ash. That adaptation is limited by
   a budget on how much the teacher may lose on general text
   ([`hparis.emobank_neural`](src/hparis/emobank_neural.py), [`hparis.polit_labels`](src/hparis/polit_labels.py)).
2. **Sentence-level scoring.** Each English speech is split into sentences. The teacher scores every
   sentence, and the speech score is the word-weighted mean, as in the target's *chunks weighted mean*
   ([`hparis.v7_mimic`](src/hparis/v7_mimic.py)).
3. **Bridge to French.** On English speeches, a LightGBM + MLP model learns to reproduce the teacher's
   scores from the features provided with the data. Its inputs are the columns computed on the organizers'
   English translation, plus the native-language columns that pass an adversarial check: no single column
   may reveal the language. The bridge then scores the French speeches
   ([`hparis.bridge_v2`](src/hparis/bridge_v2.py)).
4. **Fixed blend and calibration (preset `s14`).** Arousal is the bridged teacher alone. Valence blends it
   with an earlier ensemble, language by language. Every constant is computed once from unlabelled
   predictions, so 10 rows score exactly as they would in a full run
   ([`hparis.v7_blend`](src/hparis/v7_blend.py)).

The repository also covers **Task 2**, a study of how emotion varies with context: topics, institution,
year and speech format. It splits each speech's predicted emotion into what its context predicts and what
remains. The result is the [White Book](reports/task2/white_book.pdf). One of its findings: in the Commons,
85 % of the rise in arousal from 1988 to 2019 happens *within* topics, so it is not explained by a change of
agenda.

## Quickstart

```bash
git clone https://github.com/desire-del/hparis.git && cd hparis
make setup      # .venv + dependencies + editable install of the hparis package
make test       # unit tests on synthetic data: no dataset needed
make help       # list every target
```

Reproducing the model needs the competition data, which is not redistributable, and the public rating
datasets. [`data/README.md`](data/README.md) explains where each file goes. With the data in place:

```bash
make parquet preprocess                    # raw CSV -> parquet, plus cleaning flags
make v7-v5 v7                              # retrain the v7 pipeline -> models/v7_final_s14.joblib
make predict FILE=data/raw/x_test_final.csv  # -> submissions/live.csv
```

## Repository map

| Path | What is inside |
|---|---|
| [`src/hparis/`](src/hparis) | The Python package. The final pipeline: `emobank_neural` (teacher), `polit_labels` (political adaptation), `v7_mimic` (sentence scoring), `bridge_v2` (French bridge), `v7_blend` (final blend), `live_predict`. Shared building blocks: `cv` (folds grouped by text), `evaluate` (Lin's CCC), `preprocess`, `columns`. The other modules are earlier iterations (lexicons, ranking models, HMVAT Transformer, v5/v6 ensembles). |
| [`src/hparis/task2/`](src/hparis/task2) | Task 2: topic models, additive context decomposition, statistics, figures |
| [`scripts/`](scripts) | Command-line entry points: data conversion, inference, Task 2 reports, earlier experiments |
| [`tests/`](tests) | Unit tests (pytest) on synthetic data, including checks of the contest rules (no AutoML package, license headers) |
| [`notebooks/`](notebooks) | Exploratory data analysis and data audit |
| [`reports/`](reports) | Validation results (`v7_polit_*.json`), explanation and robustness figures, Task 2 results and White Book |
| [`configs/`](configs) | Configuration of the HMVAT Transformer experiments |
| [`assets/`](assets) | Figures used in this README |

Module docstrings sometimes cite `docs/*.md`. Those design notes were internal to the team and are not
published. The [write-up](https://desire-del.github.io/projects/hickathon-2026/) covers their content.

## Data and compliance

The competition data belongs to the organizers and is **not** in this repository. The repository contains
no speeches, speech excerpts or names of members of parliament. Published reports contain aggregate
statistics only. No model output is used to draw conclusions about a named person.

## Team

A team of four, formed by the organizers. Three of us committed to this repository:

| | Main contributions |
|---|---|
| [@desire-del](https://github.com/desire-del) | Repository and team workflow; data audit and problem statement; folds grouped by text; preprocessing; CCC metric; the first teacher-and-bridge model; Task 2 analysis and White Book |
| [@ayoub-aitkaddi](https://github.com/ayoub-aitkaddi) | Lexicon scorers, EmoBank text model, benchmarks on human annotations, v5 and v6 ensembles, and the v7 modules: neural teacher, political labels, bridge v2 and final blend |
| [@jean-guillaum3](https://github.com/jean-guillaum3) | Complete exploratory data analysis notebook |

## License

Developed during the « HI!CKATHON » contest, organized at the request of HEC Paris and Institut
Polytechnique de Paris in the context of the Hi! PARIS Center. The code is released under the
**GNU LGPL v3 or later** ([COPYING.LESSER](COPYING.LESSER), which extends [COPYING](COPYING)), as
required by Art. 10 of the contest rules. The dataset is not covered by this license.
