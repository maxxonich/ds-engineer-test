"""Predict targets for a CSV file with the saved model.

    python predict.py --input data/hidden_test.csv --model model.joblib --output predictions.csv

The output has one column, "target", in the same row order as the input.
"""
import argparse

import joblib
import pandas as pd

from features import build_features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/hidden_test.csv")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--output", default="predictions.csv")
    args = p.parse_args()

    df = pd.read_csv(args.input)
    model = joblib.load(args.model)
    preds = model.predict(build_features(df))

    pd.DataFrame({"target": preds}).to_csv(args.output, index=False)
    print(f"wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
