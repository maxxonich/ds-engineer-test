# Task 2: regression on tabular data

Predict `target` from 53 anonymous columns. Metric: RMSE.

## Results

Holdout = 18,000 rows that took no part in feature selection, tuning or model choice. CV = 5 folds on the other 72,000.

| model | features | CV RMSE | holdout RMSE |
|---|---|---|---|
| predict the mean | none | 28.9 | 29.1 |
| ridge | 53 raw | 28.9 | 29.1 |
| LightGBM | 53 raw | 1.1e-2 | 1.0e-2 |
| XGBoost | 53 raw | 1.1e-2 | 9.8e-3 |
| CatBoost | 53 raw | 3.0e-3 | 2.4e-3 |
| MLP | `6²`, `7` | 2.6e-2 | 4.4e-2 |
| extra trees | `6²`, `7` | 4.2e-3 | 3.5e-3 |
| LightGBM, tuned | `6²`, `7` | 2.6e-3 | 2.3e-3 |
| XGBoost, tuned | `6²`, `7` | 2.0e-3 | 1.6e-3 |
| random forest | `6²`, `7` | 1.2e-3 | 9.6e-4 |
| CatBoost, tuned | `6²`, `7` | 1.2e-3 | 1.2e-3 |
| **LightGBM with linear trees, tuned (final)** | `6²`, `7` | **1.1e-4** | **1.4e-4** |
| ridge (reference) | `6²`, `7` | 5.0e-8 | 4.0e-8 |
| formula `col6² + col7` | `6²`, `7` | 6.6e-15 | 6.6e-15 |

## Setup

Python 3.12.

```bash
cd regression
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On macOS LightGBM and XGBoost need OpenMP (`brew install libomp`).

Put `train.csv` and `hidden_test.csv` into `regression/data/` (they are not in git, `train.csv` is ~76 MB).

## Run

```bash
python train.py
python predict.py
```

`train.py` runs 5-fold CV, scores the holdout, refits on all rows and writes `model.joblib` and `metrics.json`. `predict.py` writes `predictions.csv` (one `target` column, same row order as the input). Both take `--help`. The other models from the table, apart from the mean and ridge baselines, can be trained with `--algorithm`, for example `--algorithm catboost` or `--algorithm formula`.

Tests run on synthetic data and don't need the CSV files:

```bash
pip install pytest
pytest -q
```

## The notebook

`analysis.ipynb` is saved with all outputs, so it can be read without running.

- **Part 1, EDA**: data quality, distributions of all columns, correlations, mutual information, the formula discovery step by step, leakage investigation.
- **Part 2, modelling**: baselines, advanced models, feature engineering and selection with noise probes, Optuna tuning, CV and holdout, SHAP, permutation importance, partial dependence, residual analysis, final choice.
- **Part 3, extra**: stacking, a PyTorch network with trainable input gates, conformal prediction intervals, robustness to noise, model size and speed.

To re-run it: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 analysis.ipynb`. A run that tunes from scratch took about 30 minutes on a busy 16-core laptop. Trials are cached in `optuna_studies.db`, and a run that reuses them takes about 13 minutes. The static copies of the plotly charts need a local Chrome (or run `plotly_get_chrome` once).

## How the formula was found

1. Pearson and Spearman correlation with the target are below 0.013 for every column.
2. Mutual information is about 4.6 for column `6` and about 0.01 for the rest, so the dependence is strong but not monotonic.
3. Plotting the target against column `6` shows a parabola.
4. Fitting `a*col6² + b` gives a = 1, b = 0.5, with a residual that is uniform on an interval of width 1.
5. The remainder `target - col6²` has correlation 1.0 with column `7`.
6. A greedy sparse regression over transforms of all columns picks the same two terms with coefficients 1 and 1.

## Data leakage

Column `6` is ± the square root of the integer part of the target and column `7` is its fractional part. There are no duplicated rows, no overlap between train and hidden test, no signal in row order and no train/test shift (adversarial AUC 0.50). Without columns `6` and `7` the other columns give nothing beyond the baseline.

This is leakage at feature level. Both columns exist in the hidden test, so the models work here, but on a real project I would first find out how they are produced. If they aren't available before the target is known, none of these models is usable.

## Final model

LightGBM with `linear_tree=True` on `col6²` and `col7`:

- lowest CV error among the non-linear models, confirmed on the holdout;
- linear models inside the leaves suit a target that is linear within any region;
- two features, so easy to explain.

Its predictions on the hidden test differ from the formula by at most 0.00095. The formula is exact and more accurate than anything learned, and ridge on the two engineered features is nearly as good because it receives the formula's terms directly. The boosted model is submitted because the task asks for an ML model; `python train.py --algorithm formula` gives the exact alternative.

## Files

- `analysis.ipynb`: the analysis
- `features.py`: feature engineering
- `models.py`: model definitions, split, cross-validation
- `train.py`, `predict.py`: command line scripts
- `best_params.json`: tuned parameters written by the notebook
- `predictions.csv`: predictions for `hidden_test.csv`
- `tests/`, `requirements.txt`
