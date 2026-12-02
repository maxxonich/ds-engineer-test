"""Tests run on synthetic data with the same structure, so they don't need the CSVs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import SELECTED, build_features, candidate_features
from models import cross_validate, make_model, rmse, split_holdout

ROOT = Path(__file__).resolve().parents[1]


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    data = {str(i): rng.uniform(0, 15, n) for i in range(53)}
    k = rng.integers(0, 100, n)
    sign = rng.choice([-1, 1], n)
    data["6"] = sign * np.sqrt(k)
    data["7"] = rng.random(n)
    data["8"] = (sign > 0).astype(int)
    df = pd.DataFrame(data)
    df["target"] = k + df["7"]
    return df


def test_selected_features():
    df = synthetic(50)
    X = build_features(df)
    assert list(X.columns) == SELECTED
    np.testing.assert_allclose(X["sq_6"] + X["7"], df["target"])


def test_candidates_never_contain_target():
    C = candidate_features(synthetic(20))
    assert "target" not in C.columns and "sq_target" not in C.columns
    assert C.columns.is_unique


def test_fast_path_matches_candidate_pool():
    df = synthetic(20)
    pd.testing.assert_frame_equal(build_features(df, ["sq_6", "7"]), candidate_features(df)[["sq_6", "7"]],
                                  check_dtype=False)
    assert list(build_features(df, ["abs_6", "7"]).columns) == ["abs_6", "7"]


def test_missing_column_is_reported():
    with pytest.raises(KeyError, match="6"):
        build_features(synthetic(5).drop(columns="6"))


def test_holdout_split_is_disjoint_and_repeatable():
    df = synthetic(200)
    dev, hold = split_holdout(df)
    assert not set(dev.index) & set(hold.index)
    assert len(dev) + len(hold) == len(df)
    assert split_holdout(df)[1].index.equals(hold.index)


def test_formula_is_exact():
    df = synthetic(100)
    pred = make_model("formula").fit(build_features(df)).predict(build_features(df))
    assert rmse(df["target"], pred) < 1e-9


def test_out_of_fold_predictions_cover_every_row():
    df = synthetic(300)
    scores, oof = cross_validate("formula", build_features(df), df["target"])
    assert len(scores) == 5
    np.testing.assert_allclose(oof, df["target"])


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("nope")


@pytest.mark.parametrize("algorithm, limit", [("formula", 1e-9), ("lightgbm_linear", 0.5), ("catboost", 3.0)])
def test_train_then_predict_from_the_terminal(tmp_path, algorithm, limit):
    train, new = synthetic(1500, seed=1), synthetic(200, seed=2)
    train.to_csv(tmp_path / "train.csv", index=False)
    new.drop(columns="target").to_csv(tmp_path / "new.csv", index=False)

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True, text=True)

    run("train.py", "--train", str(tmp_path / "train.csv"), "--model-out", str(tmp_path / "m.joblib"),
        "--metrics", str(tmp_path / "m.json"), "--algorithm", algorithm, "--no-cv")
    run("predict.py", "--input", str(tmp_path / "new.csv"), "--model", str(tmp_path / "m.joblib"),
        "--output", str(tmp_path / "p.csv"))

    preds = pd.read_csv(tmp_path / "p.csv")
    assert list(preds.columns) == ["target"] and len(preds) == len(new)
    assert rmse(new["target"], preds["target"]) < limit
    assert json.loads((tmp_path / "m.json").read_text())["algorithm"] == algorithm
