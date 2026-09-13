PYTHON ?= python
DATA ?= data/people

.PHONY: help install reproduce five six ablation clean

help:
	@echo "make install    - pip install pinned dependencies"
	@echo "make reproduce  - headline 5-class LOSO: main table + confusion matrix"
	@echo "make six        - 6-class LOSO benchmark"
	@echo "make ablation   - four-model ensemble ablation (needs lightgbm+xgboost)"
	@echo "make clean      - remove generated results/*"

install:
	$(PYTHON) -m pip install -r requirements.txt

# Regenerates results/canonical_rf_predictions_fiveclass.csv and
# results/confusion_matrix_fiveclass.png, and prints the main results table.
reproduce five:
	$(PYTHON) scripts/canonical_rf_loso.py --data-dir $(DATA) --classes five

six:
	$(PYTHON) scripts/canonical_rf_loso.py --data-dir $(DATA) --classes six

ablation:
	$(PYTHON) scripts/ensemble_ablation.py --data-dir $(DATA) --classes five

clean:
	rm -f results/*.csv results/*.png results/*.joblib
