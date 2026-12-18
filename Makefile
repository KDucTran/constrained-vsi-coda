.PHONY: test verify quick reproduce paper clean

PYTHON ?= python3

test:
	$(PYTHON) -m unittest discover -s tests -v

verify:
	$(PYTHON) scripts/verify_paper_tables.py

quick:
	$(PYTHON) scripts/reproduce_all.py --mode quick

reproduce:
	$(PYTHON) scripts/reproduce_all.py --mode full
	$(PYTHON) scripts/verify_paper_tables.py --results-dir results/latest_full_run

paper:
	cd paper && lualatex -interaction=nonstopmode Manuscript_Clean_EAAI_26_31928.tex && bibtex Manuscript_Clean_EAAI_26_31928 && lualatex -interaction=nonstopmode Manuscript_Clean_EAAI_26_31928.tex && lualatex -interaction=nonstopmode Manuscript_Clean_EAAI_26_31928.tex

clean:
	rm -rf build results/quick_smoke_run results/latest_run __pycache__ src/__pycache__ tests/__pycache__
