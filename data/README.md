# Data

Nothing in this folder is versioned except this file: the competition data belongs to the Hi!ckathon
2026 organizers and may not be redistributed, and the public rating datasets keep their own licenses.

```
data/
  raw/          competition files (from the organizers)
  processed/    outputs of `make parquet` and `make preprocess`, caches
  external/     public human-rated datasets, downloaded by hand
```

## Competition files: `data/raw/`

| File | Content |
|---|---|
| `x_train_final.csv` | speeches without labels: `id`, `clean_text`, `date`, `source`, plus about 214 provided features |
| `x_test_final.csv` | test speeches, same columns |
| `y_test_zero.csv` | submission template (`id`, valence, arousal) |
| `x_Italia.csv` | extra Italian corpus, unlabeled (no `id` or `source`) |

`make parquet` converts them to parquet. `make preprocess` then adds columns without changing any
provided value: `year`, `lang`, flags for the lexicon features that fall back to 0.5 when no word
matches, and duplicate keys (`n_copies`, `is_formula`) used to group cross-validation folds by text
(`hparis.cv.make_folds`).

## Public rating datasets: `data/external/`

| Path | Dataset | Used for |
|---|---|---|
| `emobank/emobank.csv` | EmoBank (Buechel & Hahn, 2017) | teacher training (valence, arousal) |
| `semeval2018/SemEval2018-Task1-all-data/English/V-reg/` | SemEval-2018 Task 1, English V-reg (Mohammad et al., 2018) | extra valence training data |
| `cochrane_emotion/extracted/` | Cochrane et al. (2022), sentiment and activation of Canadian House of Commons sentences | political adaptation and validation |
| `gennaro_ash/extracted/` | Gennaro & Ash (2022), pairwise emotionality judgments of US Congress sentences | political adaptation and validation (arousal) |

The paths are defined in `src/hparis/emobank.py` and `src/hparis/polit_labels.py`.
