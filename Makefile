PY ?= python3

.PHONY: test lint train predict notebooks

test:
	cd islands && $(PY) -m pytest -q
	cd regression && $(PY) -m pytest -q
	cd mnist && $(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

train:
	cd regression && $(PY) train.py

predict:
	cd regression && $(PY) predict.py

notebooks:
	cd regression && for nb in analysis; do \
		$(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $$nb.ipynb || exit 1; \
	done
