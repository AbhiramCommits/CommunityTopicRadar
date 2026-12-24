PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTHON_VERSION ?= python3.11

export PYTHONPATH := src

.PHONY: setup ingest scrape analyze brief export dashboard test lint verify all refresh

.NOTPARALLEL:

setup:
	$(PYTHON_VERSION) -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

ingest:
	$(PYTHON) -m ctr.cli ingest --snapshot

scrape:
	$(PYTHON) -m ctr.cli ingest

analyze:
	$(PYTHON) -m ctr.cli analyze

brief:
	$(PYTHON) -m ctr.cli brief

export:
	$(PYTHON) -m ctr.cli export

dashboard:
	$(PYTHON) -m streamlit run src/ctr/dashboard.py

test:
	$(PYTHON) -m pytest --cov=src/ctr --cov-report=term-missing --cov-fail-under=85

lint:
	$(PYTHON) -m ruff check .

verify:
	$(PYTHON) scripts/verify_results.py

# The committed dataset.
all: ingest analyze brief export

# The newest posts from the live API.
refresh: scrape analyze brief export

