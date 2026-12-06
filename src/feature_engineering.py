"""Rolling statistics and trend features for the RUL model.

All features are causal (use only the current and past cycles of an engine), so computing them on a
full history and reading one row is identical to computing them on the history up to that cycle.
"""
import numpy as np
import pandas as pd

from . import config as C


def _slope(window_values: np.ndarray) -> float:
    n = len(window_values)
    if n < 2:
        return 0.0
    t = np.arange(n, dtype=float)
    t -= t.mean()
    return float((t * (window_values - window_values.mean())).sum() / (t ** 2).sum())


def build_features(
    scaled: pd.DataFrame,
    sensors,
    anomaly_score: pd.Series,
    roll=C.ROLL_WINDOW,
    slope_w=C.SLOPE_WINDOW,
) -> pd.DataFrame:
    """
    scaled: DataFrame with columns unit, cycle + scaled sensor columns (sorted by unit, cycle)
    anomaly_score: VAE anomaly score aligned with `scaled`
    """
    df = scaled[C.INDEX_COLS + list(sensors)].copy()
    df["anomaly_score"] = np.asarray(anomaly_score)
    g = df.groupby("unit", sort=False)

    out = {"cycle": df["cycle"].values}
    for s in sensors:
        out[s] = df[s].values
        out[f"{s}_roll_mean"] = g[s].transform(lambda x: x.rolling(roll, min_periods=1).mean()).values
        out[f"{s}_slope"] = (
            g[s].transform(lambda x: x.rolling(slope_w, min_periods=2).apply(_slope, raw=True)).fillna(0.0).values
        )
    out["anomaly_score"] = df["anomaly_score"].values
    out["anomaly_score_roll_mean"] = g["anomaly_score"].transform(
        lambda x: x.rolling(roll, min_periods=1).mean()
    ).values
    return pd.DataFrame(out, index=scaled.index)


def feature_names(sensors):
    names = ["cycle"]
    for s in sensors:
        names += [s, f"{s}_roll_mean", f"{s}_slope"]
    names += ["anomaly_score", "anomaly_score_roll_mean"]
    return names
