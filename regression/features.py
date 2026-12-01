"""Feature engineering shared by train.py and predict.py."""
import pandas as pd

# Column "6" holds +-sqrt(k) for an integer k, and column "7" is the fractional
# part of the target (see the EDA notebook). Squaring column "6" gives back k.
USED_COLUMNS = ["6", "7"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input: squared column 6 and column 7."""
    missing = [c for c in USED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"input is missing columns: {missing}")
    out = pd.DataFrame(index=df.index)
    out["sq_6"] = df["6"] ** 2
    out["frac_7"] = df["7"]
    return out
