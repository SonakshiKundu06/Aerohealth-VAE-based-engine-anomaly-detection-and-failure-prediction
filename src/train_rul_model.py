"""Train the XGBoost RUL regressor (sensors + rolling stats + trends + VAE anomaly score).

Run:  python -m src.train_rul_model        (after python -m src.train_vae)
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from . import config as C
from . import evaluation as EV
from .inference import make_feature_matrix, risk_category, score_anomalies
from .vae_model import load_vae


def _features(df, vae, scaler, sensors):
    df = df.sort_values(C.INDEX_COLS).reset_index(drop=True)
    X, _, _, score = score_anomalies(vae, scaler, sensors, df)
    return df, make_feature_matrix(df, X, sensors, score), score


def run():
    meta = json.loads(C.SELECTED_SENSORS_PATH.read_text())
    sensors = meta["selected_sensors"]
    scaler = joblib.load(C.SCALER_PATH)
    vae = load_vae()

    train_all = pd.read_csv(C.TRAIN_PROCESSED)
    test_all = pd.read_csv(C.TEST_PROCESSED)

    tr, F_tr, _ = _features(train_all[train_all["split"] == "train"], vae, scaler, sensors)
    va, F_va, _ = _features(train_all[train_all["split"] == "val"], vae, scaler, sensors)
    te, F_te, _ = _features(test_all, vae, scaler, sensors)

    y_tr = tr["RUL"].clip(upper=C.RUL_CAP).values
    y_va = va["RUL"].clip(upper=C.RUL_CAP).values
    print(f"RUL model: {len(F_tr)} train rows, {len(F_va)} validation rows, {F_tr.shape[1]} features")

    model = xgb.XGBRegressor(**C.XGB_PARAMS)
    model.fit(F_tr, y_tr, eval_set=[(F_va, y_va)], verbose=False)
    model.save_model(C.XGB_PATH)

    pred_va = np.clip(model.predict(F_va), 0, C.RUL_CAP)
    m_val = EV.rul_metrics(y_va, pred_va)

    # official test protocol: one prediction per engine at its last observed cycle
    last = te.groupby("unit")["cycle"].transform("max") == te["cycle"]
    y_te = te.loc[last, "RUL"].clip(upper=C.RUL_CAP).values
    pred_te = np.clip(model.predict(F_te[last.values]), 0, C.RUL_CAP)
    m_test = EV.rul_metrics(y_te, pred_te)

    # how often does the Low/Medium/High band match the true band?
    true_band = [risk_category(r) for r in y_te]
    pred_band = [risk_category(r) for r in pred_te]
    band_acc = float(np.mean([a == b for a, b in zip(true_band, pred_band)]))

    # naive baseline for context: always predict the mean training RUL
    base = EV.rul_metrics(y_te, np.full_like(y_te, y_tr.mean(), dtype=float))

    results = {
        "target": f"RUL capped at {C.RUL_CAP} cycles",
        "validation_engines_all_cycles": m_val,
        "official_test_last_cycle": m_test,
        "risk_band_accuracy_test": band_acc,
        "baseline_mean_predictor_test": {"MAE": base["MAE"], "RMSE": base["RMSE"]},
        "best_iteration": int(model.best_iteration),
        "n_features": int(F_tr.shape[1]),
    }
    print(json.dumps(results, indent=2))
    EV.update_metrics("rul_prediction", results)
    EV.plot_rul_predictions(y_te, pred_te, f"Test engines, last cycle (MAE {m_test['MAE']:.1f})")


if __name__ == "__main__":
    run()
