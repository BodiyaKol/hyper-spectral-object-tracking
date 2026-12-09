PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup lint test eda

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements.txt -r requirements-dev.txt

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

test:
	$(BIN)/pytest

# Both EDAs and the main split. Tanya's annotation EDA reads data/2026training.csv and
# writes results/eda_annotations/; the Drive EDA and split read results/inventory/ and
# write results/eda/ and results/splits/.
eda:
	$(BIN)/python scripts/eda_annotations/run_eda.py
	$(BIN)/python scripts/eda_annotations/video_analysis.py
	$(BIN)/python scripts/eda_annotations/create_split.py
	$(BIN)/python scripts/eda/run_eda.py
	$(BIN)/python scripts/splits/make_splits.py
