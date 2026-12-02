"""Feature engineering shared by the notebooks, train.py and predict.py."""
import numpy as np
import pandas as pd

# Result of the selection step in analysis.ipynb.
SELECTED = ["sq_6", "7"]


def candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Large pool of candidates for feature selection.

    Raw columns, the square of every column and a few extras around columns
    6, 7 and 8, which behave differently from the rest (see analysis.ipynb).
    """
    raw = df[[c for c in df.columns if c != "target"]]
    # column 8 is binary, so its square would be a copy
    squares = (raw.drop(columns="8").astype(float) ** 2).add_prefix("sq_")
    extra = pd.DataFrame(
        {
            "abs_6": raw["6"].abs(),
            "sign_6": np.sign(raw["6"]),
            "6_x_7": raw["6"] * raw["7"],
            "6_x_8": raw["6"] * raw["8"],
            "7_x_8": raw["7"] * raw["8"],
        },
        index=raw.index,
    )
    return pd.concat([raw, squares, extra], axis=1)


def build_features(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Return the model input matrix with the given (default: selected) columns."""
    columns = list(columns) if columns is not None else SELECTED
    needed = {c.removeprefix("sq_") for c in columns if c.startswith("sq_")}
    needed |= {c for c in columns if c.isdigit()}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise KeyError(f"input is missing columns: {missing}")
    if all(c.isdigit() or c.startswith("sq_") for c in columns):
        data = {c: df[c.removeprefix("sq_")].astype(float) ** (2 if c.startswith("sq_") else 1) for c in columns}
        return pd.DataFrame(data, index=df.index)
    return candidate_features(df)[columns]
