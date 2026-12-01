"""Train the regression model and save it to disk.

    python train.py --train data/train.csv --model model.joblib

Holds out 20% of the rows to report RMSE, compares the final model with a
gradient boosting model on all raw columns, then refits on the full data.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from features import build_features

TARGET = "target"


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--metrics", default="metrics.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.train)
    y = df[TARGET]
    raw = df.drop(columns=TARGET)

    tr_idx, va_idx = train_test_split(df.index, test_size=0.2, random_state=args.seed)

    # Final model: linear regression on the two engineered columns.
    X = build_features(raw)
    model = LinearRegression().fit(X.loc[tr_idx], y.loc[tr_idx])
    metrics = {"linear_engineered_rmse": rmse(y.loc[va_idx], model.predict(X.loc[va_idx]))}

    # Baseline for comparison: boosting on every raw column, no engineering.
    gbm = HistGradientBoostingRegressor(random_state=args.seed)
    gbm.fit(raw.loc[tr_idx], y.loc[tr_idx])
    metrics["gbm_raw_rmse"] = rmse(y.loc[va_idx], gbm.predict(raw.loc[va_idx]))
    metrics["target_std"] = float(y.std())

    # Refit the chosen model on everything before saving.
    model.fit(X, y)
    metrics["coef"] = dict(zip(X.columns, map(float, model.coef_)))
    metrics["intercept"] = float(model.intercept_)

    joblib.dump(model, args.model)
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
