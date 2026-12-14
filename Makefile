# Usage: make help
PY ?= .venv/bin/python

.PHONY: help test lint format site overview serve analyses reproduce
help:           ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

test:           ## unit tests (no network, no API key, no model)
	$(PY) -m unittest -v

lint:           ## ruff lint + format check
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

format:         ## apply ruff formatting
	$(PY) -m ruff format .

site:           ## rebuild docs/index.html from dataset.csv and results/
	$(PY) build_site.py

overview:       ## rebuild the technical overview report docs/overview.html
	$(PY) build_overview.py

serve:          ## dashboard + live Ask on http://127.0.0.1:8000 (needs: lms server start)
	$(PY) serve.py

analyses:       ## every analysis after modelling (minutes)
	$(PY) mondrian.py && $(PY) mixed_effects.py && $(PY) selectivity.py && $(PY) pubbias.py && $(PY) interval_grid.py

reproduce:      ## dataset -> model -> analyses -> site (needs no API key; ~10-20 min)
	$(PY) normalize.py && $(PY) model.py && $(PY) diagnostics.py && $(MAKE) analyses && $(MAKE) site
