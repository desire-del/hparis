.PHONY: setup parquet preprocess baseline submit test lint emobank affect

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

emobank:        ## EmoBank teacher (TF-IDF + Ridge, from scratch); needs data/external/emobank/emobank.csv
	.venv/bin/python -m hparis.emobank train

affect:         ## human-anchored affect transfer -> submissions/affect_*.csv (docs/AFFECT_TRANSFER.md)
	.venv/bin/python scripts/affect_transfer.py
