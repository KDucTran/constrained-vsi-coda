PYTHON ?= python3
WORKERS ?= 2

.PHONY: verify tables run-primary run-refits run-onset run-cases run-all clean

verify:
	$(PYTHON) run_pipeline.py verify

tables:
	$(PYTHON) run_pipeline.py export-tables

run-primary:
	$(PYTHON) run_pipeline.py run --suite primary-stage1 --workers $(WORKERS)
	$(PYTHON) run_pipeline.py run --suite primary-stage2 --workers $(WORKERS)

run-refits:
	$(PYTHON) run_pipeline.py run --suite refits --workers $(WORKERS)

run-onset:
	$(PYTHON) run_pipeline.py run --suite onset --workers $(WORKERS)

run-cases:
	$(PYTHON) run_pipeline.py run --suite cases --workers $(WORKERS)

run-all:
	$(PYTHON) run_pipeline.py run --suite all --workers $(WORKERS)

clean:
	rm -rf build/ results/latest_run/ extensions/checks/
