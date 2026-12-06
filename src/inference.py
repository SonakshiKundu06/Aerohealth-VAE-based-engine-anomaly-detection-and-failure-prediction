"""End-to-end inference: raw sensor history -> anomaly score, explanation, RUL and risk category."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd

from . import anomaly_detection as AD
from . import config as C
from .feature_engineering import build_features, feature_names


# ---------- failure-risk bands ----------
def risk_category(predicted_rul: float) -> str:
    """Low: > 60 cycles; Medium: 31-60; High: <= 30.

    The band is decided on the RUL rounded to whole cycles, i.e. the value shown to the user.
    """
    predicted_rul = round(float(predicted_rul))
    if predicted_rul <= C.HIGH_RISK_MAX:
        return "High"
    if predicted_rul <= C.MEDIUM_RISK_MAX:
        return "Medium"
    return "Low"


# ---------- shared building blocks (also used by training) ----------
def score_anomalies(vae, scaler, sensors, df: pd.DataFrame):
    """Return (scaled X, reconstruction, per-sensor squared error, overall anomaly score)."""
    X = scaler.transform(df[sensors].values)
    X_hat = AD.reconstruct(vae, X)
    err = AD.per_sensor_error(X, X_hat)
    return X, X_hat, err, AD.anomaly_score(err)


def make_feature_matrix(df: pd.DataFrame, X: np.ndarray, sensors, score: np.ndarray) -> pd.DataFrame:
    """Rolling/trend features for the RUL model. `df` must be sorted by unit, cycle."""
    scaled = df[C.INDEX_COLS].copy().reset_index(drop=True)
    for i, s in enumerate(sensors):
        scaled[s] = X[:, i]
    feats = build_features(scaled, sensors, pd.Series(score))
    return feats[feature_names(sensors)]


class AeroHealth:
    """Loads the saved preprocessing + both models and scores engines."""

    def __init__(self):
        from .vae_model import load_vae

        meta = json.loads(C.SELECTED_SENSORS_PATH.read_text())
        self.sensors = meta["selected_sensors"]
        self.train_units = set(meta["train_units"])
        self.val_units = set(meta["val_units"])
        self.scaler = joblib.load(C.SCALER_PATH)
        self.vae = load_vae()
        thr = AD.load_threshold()
        self.threshold = thr["threshold"]
        self.baselines = np.array(thr["healthy_sensor_baseline_error"])
        import xgboost as xgb

        self.xgb = xgb.XGBRegressor()
        self.xgb.load_model(C.XGB_PATH)

    # ----- batch scoring of a raw-sensor dataframe -----
    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(C.INDEX_COLS).reset_index(drop=True)
        X, X_hat, err, score = score_anomalies(self.vae, self.scaler, self.sensors, df)
        feats = make_feature_matrix(df, X, self.sensors, score)
        rul = np.clip(self.xgb.predict(feats), 0, C.RUL_CAP)

        out = df[C.INDEX_COLS + self.sensors + (["RUL"] if "RUL" in df else [])].copy()
        out["anomaly_score"] = score
        out["is_anomalous"] = score > self.threshold
        out["rul_pred"] = rul
        out["risk"] = [risk_category(r) for r in rul]
        for i, s in enumerate(self.sensors):
            out[f"z_{s}"] = X[:, i]
            out[f"rec_{s}"] = X_hat[:, i]
            out[f"err_{s}"] = err[:, i]
        return out

    # ----- single (engine, cycle) view -----
    def snapshot(self, scored: pd.DataFrame, unit: int, cycle: int, k: int = C.TOP_K_SENSORS) -> dict:
        row = scored[(scored["unit"] == unit) & (scored["cycle"] == cycle)]
        if row.empty:
            raise ValueError(f"No record for engine {unit}, cycle {cycle}")
        row = row.iloc[0]
        err = np.array([row[f"err_{s}"] for s in self.sensors])
        contrib = AD.contributions(err, self.baselines)
        top = AD.top_abnormal_sensors(contrib, self.sensors, k)
        by_sensor = dict(zip(self.sensors, contrib))
        is_anom = bool(row["is_anomalous"])
        return {
            "engine": int(unit),
            "cycle": int(cycle),
            "predicted_rul": float(row["rul_pred"]),
            "risk": row["risk"],
            "anomaly_score": float(row["anomaly_score"]),
            "anomaly_threshold": self.threshold,
            "is_anomalous": is_anom,
            "anomaly_status": "Detected" if is_anom else "Normal",
            "top_sensors": top,
            "contributions": by_sensor,
            "explanation": AD.explain(is_anom, top, by_sensor),
            "true_rul": float(row["RUL"]) if "RUL" in row.index else None,
        }

    def predict(self, raw_history: pd.DataFrame, unit: int, cycle: int) -> dict:
        """Convenience API: score one engine's raw history and describe the chosen cycle."""
        hist = raw_history[(raw_history["unit"] == unit) & (raw_history["cycle"] <= cycle)]
        return self.snapshot(self.score_dataframe(hist), unit, cycle)


def models_available() -> bool:
    return all(p.exists() for p in (C.SCALER_PATH, C.SELECTED_SENSORS_PATH, C.VAE_PATH, C.THRESHOLD_PATH, C.XGB_PATH))
