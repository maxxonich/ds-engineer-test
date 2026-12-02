"""Predict targets for a CSV file with a model saved by train.py.

    python predict.py --input data/hidden_test.csv --model model.joblib --output predictions.csv

The output has one column, "target", in the same row order as the input.
"""
import argparse

import joblib
import pandas as pd

from features import build_features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/hidden_test.csv")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--output", default="predictions.csv")
    args = p.parse_args()

    bundle = joblib.load(args.model)
    df = pd.read_csv(args.input)
    preds = bundle["model"].predict(build_features(df, bundle["features"]))

    pd.DataFrame({"target": preds}).to_csv(args.output, index=False)
    print(f"{bundle['algorithm']}: wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
