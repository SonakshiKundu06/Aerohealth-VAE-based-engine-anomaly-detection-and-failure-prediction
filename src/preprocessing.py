"""Cleaning, sensor selection, scaling, RUL target and engine-level split.

Run:  python -m src.preprocessing
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data_loader import load_test, load_test_rul, load_train


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by engine and cycle, drop duplicates, and report missing values."""
    df = df.sort_values(C.INDEX_COLS).reset_index(drop=True)
    n_dup = int(df.duplicated().sum())
    n_na = int(df.isna().sum().sum())
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
    if n_na:
        # forward-fill within each engine, then drop anything still missing
        df = df.groupby("unit", group_keys=False).apply(lambda g: g.ffill()).dropna()
    print(f"  clean: {n_dup} duplicate rows, {n_na} missing values handled")
    return df


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """RUL for every training cycle = last cycle of that engine - current cycle."""
    df = df.copy()
    df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def add_test_rul(test: pd.DataFrame, final_rul: pd.Series) -> pd.DataFrame:
    """True per-cycle RUL for test engines: final RUL + cycles still to go in the truncated history."""
    test = test.copy()
    last = test.groupby("unit")["cycle"].transform("max")
    test["RUL"] = (last - test["cycle"]) + test["unit"].map(final_rul)
    return test


def split_engines(units, val_fraction=C.VAL_FRACTION, seed=C.RANDOM_SEED):
    """Split engine ids (never rows) into train / validation to prevent leakage."""
    units = np.array(sorted(units))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_val = int(round(len(units) * val_fraction))
    return sorted(units[n_val:].tolist()), sorted(units[:n_val].tolist())


def select_sensors(train_df: pd.DataFrame, k=C.N_SENSORS_TO_KEEP):
    """Drop (near-)constant sensors, then keep the k most RUL-correlated (Spearman, train engines only)."""
    varying = [
        s for s in C.ALL_SENSORS
        if train_df[s].std() > 0 and train_df[s].nunique() > C.MIN_UNIQUE_VALUES
    ]
    dropped = [s for s in C.ALL_SENSORS if s not in varying]
    corr = {s: abs(train_df[s].corr(train_df["RUL"], method="spearman")) for s in varying}
    ranked = sorted(corr, key=corr.get, reverse=True)
    chosen = set(ranked[:k])
    selected = [s for s in varying if s in chosen]  # keep original sensor order
    return selected, dropped, corr


def scale(df: pd.DataFrame, scaler: StandardScaler, sensors) -> np.ndarray:
    return scaler.transform(df[sensors].values)


def run():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning raw data")
    train = add_rul(clean(load_train()))
    test = add_test_rul(clean(load_test()), load_test_rul())

    train_units, val_units = split_engines(train["unit"].unique())
    train["split"] = np.where(train["unit"].isin(val_units), "val", "train")
    fit_df = train[train["split"] == "train"]

    print("Selecting sensors (train engines only)")
    selected, dropped, corr = select_sensors(fit_df)
    print(f"  dropped (no variation): {dropped}")
    print(f"  kept {len(selected)}: {selected}")

    # Standardise relative to NORMAL behaviour: fit on healthy cycles of training engines only, so a
    # z-score of 3 means "3 healthy standard deviations from normal".
    healthy_fit = fit_df[fit_df["RUL"] > C.HEALTHY_RUL_MIN]
    scaler = StandardScaler().fit(healthy_fit[selected].values)

    joblib.dump(scaler, C.SCALER_PATH)
    with open(C.SELECTED_SENSORS_PATH, "w") as f:
        json.dump(
            {
                "selected_sensors": selected,
                "dropped_sensors": dropped,
                "abs_spearman_with_rul": {k: round(v, 4) for k, v in corr.items()},
                "train_units": train_units,
                "val_units": val_units,
            },
            f,
            indent=2,
        )

    keep = C.INDEX_COLS + C.SETTING_COLS + selected + ["RUL"]
    train[keep + ["split"]].to_csv(C.TRAIN_PROCESSED, index=False)
    test[keep].to_csv(C.TEST_PROCESSED, index=False)
    print(f"  train engines: {len(train_units)}, validation engines: {len(val_units)}")
    print(f"  wrote {C.TRAIN_PROCESSED.name}, {C.TEST_PROCESSED.name}, scaler, selected sensors")


if __name__ == "__main__":
    run()
