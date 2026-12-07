PY := .venv/bin/python
MODELS := models

.PHONY: help setup test lint parquet preprocess \
        v7 v7-v5 v7-teacher v7-polit v7-mimic v7-blend predict task2 \
        baseline submit submissions3 mlar0 rank emobank affect affect2 \
        hmvat-prepare hmvat-smoke hmvat-t3 hmvat-t4 hmvat-t5 hmvat-t6 hmvat-report

help:           ## list the targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

# ---------------------------------------------------------------- setup and checks
setup:          ## create .venv, install the dependencies and the package (editable)
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt -e .

test:           ## unit tests (synthetic data, no dataset needed)
	.venv/bin/pytest -q

lint:           ## ruff
	.venv/bin/ruff check src tests scripts

# ---------------------------------------------------------------- data (see data/README.md)
parquet:        ## convert the raw competition CSVs to parquet
	$(PY) scripts/convert_to_parquet.py

preprocess:     ## add date/lang, 0.5-fallback flags and duplicate keys -> data/processed/*_prep.parquet
	$(PY) scripts/preprocess.py

# ---------------------------------------------------------------- v7: final model (preset s14)
v7: v7-teacher v7-polit v7-mimic v7-blend  ## retrain the whole v7 pipeline (needs models/ensemble_v5_candidate.joblib, see v7-v5)

v7-v5:          ## v5 ensemble, the valence component blended with the v7 mimic
	PYTHONPATH=src $(PY) -m hparis.ensemble_fit --v5 --out $(MODELS)/ensemble_v5_candidate.joblib

v7-teacher:     ## 1. English teacher from scratch: PPMI+SVD vectors, SIF, Ridge+MLP heads on EmoBank
	PYTHONPATH=src $(PY) -m hparis.emobank_neural train

v7-polit:       ## 2. political adaptation (Cochrane et al. 2022, Gennaro & Ash 2022) + punctuation
	PYTHONPATH=src $(PY) -m hparis.polit_labels --model-path $(MODELS)/emobank_neural_polit_punct.joblib train --punctuation

v7-mimic:       ## 3. sentence-level scoring in English + bridge v2 to French (~25 min CPU)
	PYTHONPATH=src $(PY) -m hparis.v7_mimic fit --teacher neural --teacher-path $(MODELS)/emobank_neural_polit_punct.joblib \
	    --bridge v2 --cache data/processed/bridge2_sample.joblib --out $(MODELS)/v7_mimic_polit_punct.joblib

v7-blend:       ## 4. final model: per-language blend with fixed calibration -> models/v7_final_s14.joblib
	PYTHONPATH=src $(PY) -m hparis.v7_blend build --preset s14 --v5 $(MODELS)/ensemble_v5_candidate.joblib \
	    --mimic $(MODELS)/v7_mimic_polit_punct.joblib --out $(MODELS)/v7_final_s14.joblib

predict:        ## score a CSV with the v7 model: make predict FILE=path/to/speeches.csv
	$(PY) scripts/run_inference.py $(FILE)

# ---------------------------------------------------------------- Task 2: emotion in context
task2:          ## topics, contextual decomposition, robustness and White Book -> reports/task2/
	PYTHONPATH=src $(PY) scripts/task2_topics.py compare
	PYTHONPATH=src $(PY) scripts/task2_topics.py fit
	PYTHONPATH=src $(PY) scripts/task2_phase1_report.py
	PYTHONPATH=src $(PY) scripts/task2_emotion.py --instrument final
	PYTHONPATH=src $(PY) scripts/task2_emotion.py --instrument final --topics dict --no-figures --n-boot 100
	for i in m1_affect rank_xview textlex hmvat_T4; do \
	    PYTHONPATH=src $(PY) scripts/task2_emotion.py --instrument $$i --no-figures --n-boot 50; done
	PYTHONPATH=src $(PY) scripts/task2_phase23_report.py --instrument final
	PYTHONPATH=src $(PY) scripts/task2_robustness.py
	PYTHONPATH=src $(PY) scripts/task2_white_book.py

# ---------------------------------------------------------------- earlier iterations (v1-v6)
baseline:       ## supervised LightGBM baseline with grouped CV (needs labels)
	$(PY) -m hparis.train --model lgbm --sample 100000

submit:         ## predict with the baseline -> submissions/
	$(PY) -m hparis.predict --model-path $(MODELS)/lgbm.joblib

submissions3:   ## lexicon candidates: NRC raw, shrinkage, learned lexicon
	$(PY) scripts/make_submissions.py

mlar0:          ## MLAR-0 multi-view latent model
	$(PY) scripts/mlar0.py

rank:           ## pairwise ranking model f(X) -> (V, A)
	$(PY) scripts/rank_model.py

emobank:        ## first EmoBank teacher (TF-IDF + Ridge); needs data/external/emobank/emobank.csv
	$(PY) -m hparis.emobank train

affect:         ## affect transfer: EmoBank teacher + LightGBM bridge to French
	$(PY) scripts/affect_transfer.py

affect2:        ## affect transfer V2: arousal model + valence intensity
	$(PY) scripts/affect_v2.py

hmvat-prepare:  ## HMVAT cache: robust-z features, family scores, token chunks
	$(PY) scripts/hmvat.py prepare

hmvat-smoke:    ## HMVAT end-to-end check on 3k speeches (~3 min CPU)
	$(PY) scripts/hmvat.py smoke

hmvat-t3:       ## HMVAT tabular variant (~45 min CPU)
	$(PY) scripts/hmvat.py train --variant T3 --robustness

hmvat-t4:       ## + hierarchical text Transformer
	$(PY) scripts/hmvat.py train --variant T4 --robustness

hmvat-t5:       ## + MLM and consistency learning
	$(PY) scripts/hmvat.py train --variant T5 --robustness

hmvat-t6:       ## seed ensemble: make hmvat-t6 RUNS="models/hmvat/<run> ..."
	$(PY) scripts/hmvat.py ensemble --runs $(RUNS) --name T6

hmvat-report:   ## reports/hmvat_results.md from reports/hmvat/results.jsonl
	$(PY) scripts/hmvat.py report
