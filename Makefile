.PHONY: install install-sweep structures featurize sweep figures test lint clean

install:
	pip install -e ".[dev]"

install-sweep:
	pip install -e ".[sweep]"

structures:
	python scripts/01_fetch_structures.py

featurize:
	python scripts/02_featurize.py

sweep:
	python scripts/03_run_sweep.py

figures:
	python scripts/04_make_figures.py

test:
	pytest -q

lint:
	ruff check src scripts tests

clean:
	rm -rf figures/*.png tables/*.csv
