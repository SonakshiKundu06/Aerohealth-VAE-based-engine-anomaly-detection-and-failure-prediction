"""Metrics and report figures."""
import json

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config as C


# ---------- RUL ----------
def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def nasa_score(y_true, y_pred):
    """Asymmetric C-MAPSS scoring function (late predictions penalised more). Lower is better."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def rul_metrics(y_true, y_pred):
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "NASA_score": nasa_score(y_true, y_pred)}


# ---------- anomaly detection ----------
def anomaly_metrics(scores, rul, threshold, degraded_rul=C.ANOMALY_LABEL_RUL):
    """Evaluate the detector on unseen engines. Positive class = degraded cycle (RUL <= degraded_rul)."""
    scores, rul = np.asarray(scores), np.asarray(rul)
    y = (rul <= degraded_rul).astype(int)
    pred = (scores > threshold).astype(int)
    out = {
        "threshold": float(threshold),
        "degraded_label": f"RUL <= {degraded_rul}",
        "n_samples": int(len(y)),
        "n_degraded": int(y.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "false_positive_rate_on_healthy": float(pred[y == 0].mean()) if (y == 0).any() else None,
    }
    for r in (50, 25):  # how well is a clearly degrading engine detected?
        m = rul <= r
        out[f"recall_RUL_le_{r}"] = float(pred[m].mean()) if m.any() else None
        out[f"roc_auc_RUL_le_{r}"] = float(roc_auc_score(rul <= r, scores)) if m.any() else None
    return out


def update_metrics(section: str, values: dict, path=C.METRICS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = values
    path.write_text(json.dumps(data, indent=2))


# ---------- figures ----------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_sensor_trends(df, sensors, path=None, units=(1, 2, 3)):
    """df: processed train frame with raw sensors and RUL."""
    plt = _plt()
    path = path or C.FIGURES_DIR / "sensor_trends.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    show = sensors[:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=False)
    for ax, s in zip(axes.ravel(), show):
        for u in units:
            e = df[df["unit"] == u]
            ax.plot(e["cycle"], e[s], lw=1, label=f"Engine {u}")
        ax.set_title(C.SENSOR_DESCRIPTIONS[s].split(" - ")[0] + f" ({s})")
        ax.set_xlabel("cycle")
    axes[0, 0].legend()
    fig.suptitle("Sensor trends across engine life (raw units)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_anomaly_scores(frame, threshold, units=(1, 2, 3), path=None):
    """frame: columns unit, cycle, anomaly_score (validation or test engines)."""
    plt = _plt()
    path = path or C.FIGURES_DIR / "anomaly_scores.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for u in units:
        e = frame[frame["unit"] == u]
        ax.plot(e["cycle"], e["anomaly_score"], lw=1.2, label=f"Engine {u}")
    ax.axhline(threshold, color="red", ls="--", label="Anomaly threshold")
    ax.set_yscale("log")
    ax.set_xlabel("cycle")
    ax.set_ylabel("VAE anomaly score (log)")
    ax.set_title("Anomaly-score progression")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rul_predictions(y_true, y_pred, title, path=None):
    plt = _plt()
    path = path or C.FIGURES_DIR / "rul_predictions.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=18, alpha=0.7)
    lim = [0, max(np.max(y_true), np.max(y_pred)) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True RUL (capped, cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
