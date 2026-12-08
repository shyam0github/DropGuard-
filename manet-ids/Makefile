PY := python
CONFIG ?= configs/sim_default.yaml

.PHONY: install simulate featurize train evaluate app test clean all

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

simulate:
	$(PY) -m manetids.cli simulate --config $(CONFIG)

featurize:
	$(PY) -m manetids.cli featurize --config $(CONFIG)

train:
	$(PY) -m manetids.cli train --config configs/train.yaml

evaluate:
	$(PY) -m manetids.cli evaluate --config configs/train.yaml

sweep:
	$(PY) -m manetids.cli sweep --config configs/sweep.yaml

app:
	streamlit run src/manetids/app/dashboard.py

test:
	$(PY) -m pytest

clean:
	rm -rf data/raw/* data/processed/* artifacts/models/* artifacts/figures/*
	find . -name '__pycache__' -type d -exec rm -rf {} +

all: simulate featurize train evaluate
