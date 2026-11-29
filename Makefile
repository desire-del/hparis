.PHONY: setup parquet preprocess submissions3 mlar0 baseline submit test lint emobank affect task2 prism

setup:          ## create venv + install deps
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt -e .

parquet:        ## convert raw CSVs to parquet (much faster to load)
	.venv/bin/python scripts/convert_to_parquet.py

preprocess:     ## add date/lang, 0.5-fallback flags, duplicate keys -> data/processed/*_prep.parquet
	.venv/bin/python scripts/preprocess.py

baseline:       ## train baseline model with CV
	.venv/bin/python -m hparis.train --model lgbm --sample 100000

submit:         ## predict on test set and write submissions/
	.venv/bin/python -m hparis.predict --model-path models/lgbm.joblib

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests scripts

submissions3:   ## 3 candidates (NRC raw, shrinkage, learned lexicon), same calibration -> submissions/
	.venv/bin/python scripts/make_submissions.py

mlar0:          ## MLAR-0: 3 families, factor weights, diagnostics, 1 candidate (docs/MLAR.md)
	.venv/bin/python scripts/mlar0.py

emobank:        ## EmoBank teacher (TF-IDF + Ridge, from scratch); needs data/external/emobank/emobank.csv
	.venv/bin/python -m hparis.emobank train

affect:         ## human-anchored affect transfer -> submissions/affect_*.csv (docs/AFFECT_TRANSFER.md)
	.venv/bin/python scripts/affect_transfer.py

task2:          ## Task 2: topics, contextual decomposition, robustness, White Book (docs/TASK2.md)
	PYTHONPATH=src .venv/bin/python scripts/task2_topics.py compare
	PYTHONPATH=src .venv/bin/python scripts/task2_topics.py fit
	PYTHONPATH=src .venv/bin/python scripts/task2_phase1_report.py
	PYTHONPATH=src .venv/bin/python scripts/task2_emotion.py --instrument final
	PYTHONPATH=src .venv/bin/python scripts/task2_emotion.py --instrument final --topics dict --no-figures --n-boot 100
	for i in m1_affect rank_xview textlex hmvat_T4; do \
	    PYTHONPATH=src .venv/bin/python scripts/task2_emotion.py --instrument $$i --no-figures --n-boot 50; done
	PYTHONPATH=src .venv/bin/python scripts/task2_phase23_report.py --instrument final
	PYTHONPATH=src .venv/bin/python scripts/task2_robustness.py
	PYTHONPATH=src .venv/bin/python scripts/task2_white_book.py

prism:          ## PRISM web observatory: export Task 2 results to site/ (+ single-file site/prism.html)
	PYTHONPATH=src .venv/bin/python scripts/prism_export.py --bundle
