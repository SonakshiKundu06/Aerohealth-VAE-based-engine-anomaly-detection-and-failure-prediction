"""Reconstruction-error anomaly scoring and per-sensor explanations."""
import json

import numpy as np

from . import config as C


def reconstruct(vae, X: np.ndarray, batch_size=4096) -> np.ndarray:
    return np.asarray(vae.predict(X, batch_size=batch_size, verbose=0))


def per_sensor_error(X: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    """Squared reconstruction error for every row and sensor."""
    return (X - X_hat) ** 2


def anomaly_score(per_sensor_err: np.ndarray) -> np.ndarray:
    """Overall anomaly score = mean squared reconstruction error across sensors."""
    return per_sensor_err.mean(axis=1)


def select_threshold(healthy_val_scores: np.ndarray, percentile=C.THRESHOLD_PERCENTILE) -> float:
    """Threshold from the reconstruction-error distribution of healthy validation records."""
    return float(np.percentile(healthy_val_scores, percentile))


def sensor_baselines(healthy_val_err: np.ndarray) -> np.ndarray:
    """Typical (mean) per-sensor error on healthy validation data, used to normalise contributions."""
    return healthy_val_err.mean(axis=0)


def save_threshold(threshold, baselines, sensors, percentile, path=C.THRESHOLD_PATH):
    with open(path, "w") as f:
        json.dump(
            {
                "threshold": threshold,
                "percentile": percentile,
                "sensors": list(sensors),
                "healthy_sensor_baseline_error": [float(b) for b in baselines],
            },
            f,
            indent=2,
        )


def load_threshold(path=C.THRESHOLD_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def is_anomalous(score, threshold) -> np.ndarray:
    return np.asarray(score) > threshold


def contributions(per_sensor_err_row: np.ndarray, baselines: np.ndarray) -> np.ndarray:
    """How many times larger each sensor's error is than its normal (healthy) error.

    Normalising by the healthy baseline stops intrinsically noisy sensors from always ranking first.
    """
    return per_sensor_err_row / np.maximum(baselines, 1e-12)


def top_abnormal_sensors(contrib: np.ndarray, sensors, k=C.TOP_K_SENSORS):
    order = np.argsort(contrib)[::-1][:k]
    return [sensors[i] for i in order]


def sensor_label(s: str) -> str:
    return f"Sensor {s[1:]}"


def _join(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def explain(is_anom: bool, top_sensors, contrib_by_sensor: dict) -> str:
    """Short plain-language explanation of the current anomaly status."""
    if not is_anom:
        return (
            "Engine behaviour is within the normal range learned by the VAE. "
            "No sensor stands out from its expected healthy value."
        )
    nums = _join([s[1:] for s in top_sensors])
    word = "Sensor" if len(top_sensors) == 1 else "Sensors"
    ratios = ", ".join(f"{s[1:]}: {contrib_by_sensor[s]:.0f}x" for s in top_sensors)
    return (
        f"Abnormal engine behaviour has been detected. {word} {nums} contribute most strongly to the "
        f"anomaly because their readings differ significantly from the VAE's expected healthy values "
        f"(error vs. normal level - {ratios})."
    )
