.PHONY: setup parquet preprocess submissions3 mlar0 rank affect2 stack rel baseline submit test lint emobank affect hmvat-prepare hmvat-smoke hmvat-t3 hmvat-t4 hmvat-t5 hmvat-t6 hmvat-report task2 prism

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

affect2:        ## EmoBank teacher V2: arousal = arousal model + valence intensity (docs/LB_STACK.md)
	.venv/bin/python scripts/affect_v2.py

stack:          ## leaderboard-consistent stack of the scored files (docs/LB_STACK.md)
	.venv/bin/python scripts/lb_stack.py \
	    --v submissions/keep/m1_affect_20261128_1531.csv:0.43 submissions/keep/rank_xview_20261128_1850.csv:0.49 \
	    --a submissions/keep/m1_affect_20261128_1531.csv:0.34 submissions/keep/rank_xview_20261128_1850.csv:0.23 \
	        submissions/textlex_20261128_1235.csv:0.16 --name stack_lb

rank:           ## pairwise ranking model f(X)->(V,A): 4 variants + ensemble, all FR+EN train (scripts/rank_model.py)
	.venv/bin/python scripts/rank_model.py

rel:            ## per-language reliability rescale (V) + MLAR-0 (A), 1 candidate (docs/MLAR.md s.7)
	.venv/bin/python scripts/make_rel.py --textlex $$(ls -t submissions/textlex_*.csv | head -1) --mlar0 $$(ls -t submissions/mlar0_*.csv | head -1)

hmvat-prepare:  ## HMVAT cache: robust-z features, family scores, tiktoken chunks (docs/HMVAT.md)
	.venv/bin/python scripts/hmvat.py prepare

hmvat-smoke:    ## HMVAT end-to-end check of T1..T5 on 3k speeches (~3 min, CPU)
	.venv/bin/python scripts/hmvat.py smoke

hmvat-t3:       ## tabular HMVAT; its phase checkpoints also give T1 and T2 (~45 min CPU)
	.venv/bin/python scripts/hmvat.py train --variant T3 --robustness

hmvat-t4:       ## + hierarchical text Transformer
	.venv/bin/python scripts/hmvat.py train --variant T4 --robustness

hmvat-t5:       ## + MLM and consistency learning
	.venv/bin/python scripts/hmvat.py train --variant T5 --robustness

hmvat-t6:       ## seed ensemble (pass RUNS="models/hmvat/<run> ..."), robust harmonisation
	.venv/bin/python scripts/hmvat.py ensemble --runs $(RUNS) --name T6

hmvat-report:   ## reports/hmvat_results.md from reports/hmvat/results.jsonl
	.venv/bin/python scripts/hmvat.py report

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
