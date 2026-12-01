# Task 2: regression on tabular data

Predict `target` from 53 anonymous columns, metric is RMSE.

## Setup

```bash
cd regression
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put `train.csv` and `hidden_test.csv` into `regression/data/` (they are not in git, `train.csv` is ~76 MB).

## Run

```bash
python train.py --train data/train.csv --model model.joblib
python predict.py --input data/hidden_test.csv --model model.joblib --output predictions.csv
```

`train.py` holds out 20% of the rows, prints the validation RMSE, refits on all data and saves `model.joblib` and `metrics.json`. `predict.py` writes `predictions.csv` with a single `target` column in the same row order as the input. The finished predictions for the hidden file are already in this repo.

The EDA is in `eda.ipynb` (`jupyter notebook eda.ipynb`). The charts are plotly, so they are interactive when the notebook is open in Jupyter.

## What the data turned out to be

- No missing values, no duplicates, train and test look the same.
- The target is roughly uniform on [0, 100], so a constant guess gives RMSE ~28.9.
- Nothing is linearly correlated with it (|r| < 0.013).
- Column `6` is plus or minus the square root of an integer, and column `7` is in [0, 1). It turns out that `target = col6**2 + col7`, exact to floating point, in train and in the hidden file. Column `8` is just the sign of column `6`.
- Boosting on the 51 remaining columns does no better than the constant guess.

## Model

Linear regression on two features, `col6**2` and `col7` (see `features.py`).

| model | validation RMSE |
|---|---|
| constant | ~28.9 |
| boosting on all raw columns | ~0.02 |
| linear regression on `col6**2`, `col7` | ~1e-13 |

The fitted coefficients are 1 and 1 with a zero intercept, as expected.

## Caveat

This only works because columns 6 and 7 are basically the target split in two. On a real project I'd first find out how those columns are produced: if they're derived from the target, they won't be there at prediction time and the model is useless. For a test task I just used what the data gives.

## Files

- `eda.ipynb`: exploration
- `features.py`: feature code used by both scripts
- `train.py`, `predict.py`: CLI scripts
- `predictions.csv`: predictions for `hidden_test.csv`
- `requirements.txt`
