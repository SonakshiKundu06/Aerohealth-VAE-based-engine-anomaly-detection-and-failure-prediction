"""Train the VAE on healthy cycles, choose the anomaly threshold, evaluate the detector.

Run:  python -m src.train_vae        (after python -m src.preprocessing)
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
import pandas as pd

from . import anomaly_detection as AD
from . import config as C
from . import evaluation as EV
from .vae_model import build_vae


def run():
    keras.utils.set_random_seed(C.RANDOM_SEED)
    meta = json.loads(C.SELECTED_SENSORS_PATH.read_text())
    sensors = meta["selected_sensors"]
    scaler = joblib.load(C.SCALER_PATH)

    df = pd.read_csv(C.TRAIN_PROCESSED)
    X = scaler.transform(df[sensors].values)
    is_train = (df["split"] == "train").values
    is_val = ~is_train
    healthy = (df["RUL"] > C.HEALTHY_RUL_MIN).values

    X_tr = X[is_train & healthy]
    X_va = X[is_val & healthy]
    print(f"VAE training on {len(X_tr)} healthy cycles (RUL > {C.HEALTHY_RUL_MIN}); "
          f"healthy validation: {len(X_va)}")

    vae = build_vae(len(sensors))
    cb = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]
    hist = vae.fit(
        X_tr, X_tr, validation_data=(X_va, X_va),
        epochs=C.VAE_EPOCHS, batch_size=C.VAE_BATCH, callbacks=cb, verbose=2,
    )
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vae.save(C.VAE_PATH)

    # --- threshold from healthy validation reconstruction errors ---
    err_hv = AD.per_sensor_error(X_va, AD.reconstruct(vae, X_va))
    thr = AD.select_threshold(AD.anomaly_score(err_hv))
    base = AD.sensor_baselines(err_hv)
    AD.save_threshold(thr, base, sensors, C.THRESHOLD_PERCENTILE)
    print(f"Anomaly threshold (p{C.THRESHOLD_PERCENTILE:g} of healthy validation): {thr:.4f}")

    # --- evaluate on all cycles of unseen validation engines ---
    X_v_all = X[is_val]
    scores_v = AD.anomaly_score(AD.per_sensor_error(X_v_all, AD.reconstruct(vae, X_v_all)))
    rul_v = df.loc[is_val, "RUL"].values
    metrics = EV.anomaly_metrics(scores_v, rul_v, thr)
    metrics["epochs_trained"] = len(hist.history["loss"])
    metrics["best_val_loss"] = float(min(hist.history["val_loss"]))
    print(json.dumps(metrics, indent=2))
    EV.update_metrics("anomaly_detection", metrics)

    # --- figures ---
    EV.plot_sensor_trends(df, sensors)
    frame = df.loc[is_val, ["unit", "cycle"]].copy()
    frame["anomaly_score"] = scores_v
    first = sorted(frame["unit"].unique())[:3]
    EV.plot_anomaly_scores(frame, thr, units=first)


if __name__ == "__main__":
    run()
