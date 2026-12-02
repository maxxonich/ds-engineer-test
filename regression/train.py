"""Train the final model and save it to disk.

    python train.py --train data/train.csv --model-out model.joblib

By default this trains the model chosen in analysis.ipynb with the tuned
parameters from best_params.json. It reports 5-fold CV on the development
part, RMSE on the untouched holdout, then refits on all rows.
Use --algorithm to train any of the other models, including "formula".
"""
import argparse
import json

import joblib
import pandas as pd

from features import SELECTED, build_features
from models import cross_validate, load_best_params, make_model, rmse, split_holdout

ALGORITHMS = ["lightgbm_linear", "lightgbm", "xgboost", "catboost", "random_forest",
              "extra_trees", "mlp", "formula"]


def main() -> None:
    best = load_best_params()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--model-out", default="model.joblib")
    p.add_argument("--metrics", default="metrics.json")
    p.add_argument("--algorithm", choices=ALGORITHMS, default=best.get("final_model", "lightgbm_linear"))
    p.add_argument("--no-cv", action="store_true", help="skip cross-validation")
    args = p.parse_args()

    df = pd.read_csv(args.train)
    dev, hold = split_holdout(df)
    X_dev, X_hold, X_all = (build_features(d) for d in (dev, hold, df))
    params = best.get("params", {}).get(args.algorithm)

    metrics = {"algorithm": args.algorithm, "features": SELECTED, "params": params}
    if not args.no_cv:
        scores, _ = cross_validate(args.algorithm, X_dev, dev["target"], params)
        metrics["cv_rmse_mean"] = float(scores.mean())
        metrics["cv_rmse_std"] = float(scores.std())

    model = make_model(args.algorithm, params).fit(X_dev, dev["target"])
    metrics["holdout_rmse"] = rmse(hold["target"], model.predict(X_hold))

    model = make_model(args.algorithm, params).fit(X_all, df["target"])
    joblib.dump({"model": model, "features": SELECTED, "algorithm": args.algorithm}, args.model_out)

    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
