import pandas as pd
import pytest

from src import config as C
from src.inference import AeroHealth, models_available, risk_category


@pytest.mark.parametrize("rul,expected", [
    (0, "High"), (30, "High"), (30.4, "High"), (31, "Medium"), (60, "Medium"), (60.4, "Medium"),
    (61, "Low"), (125, "Low"),
])
def test_risk_bands(rul, expected):
    assert risk_category(rul) == expected


@pytest.mark.skipif(not models_available(), reason="models not trained yet")
def test_end_to_end_prediction():
    system = AeroHealth()
    raw = pd.read_csv(C.TEST_PROCESSED)
    unit = int(raw["unit"].iloc[0])
    last = int(raw[raw["unit"] == unit]["cycle"].max())
    out = system.predict(raw, unit, last)
    assert out["engine"] == unit and out["cycle"] == last
    assert 0 <= out["predicted_rul"] <= C.RUL_CAP
    assert out["risk"] in {"Low", "Medium", "High"}
    assert out["risk"] == risk_category(out["predicted_rul"])
    assert out["anomaly_status"] in {"Detected", "Normal"}
    assert len(out["top_sensors"]) == C.TOP_K_SENSORS


@pytest.mark.skipif(not models_available(), reason="models not trained yet")
def test_features_are_causal():
    """Scoring a truncated history must equal the same cycle scored within the full history."""
    system = AeroHealth()
    raw = pd.read_csv(C.TEST_PROCESSED)
    unit = int(raw["unit"].iloc[0])
    full = system.score_dataframe(raw[raw["unit"] == unit])
    cut = int(len(full) // 2)
    short = system.score_dataframe(raw[(raw["unit"] == unit) & (raw["cycle"] <= cut)])
    a = full[full["cycle"] == cut].iloc[0]
    b = short[short["cycle"] == cut].iloc[0]
    assert abs(a["rul_pred"] - b["rul_pred"]) < 1e-3
    assert abs(a["anomaly_score"] - b["anomaly_score"]) < 1e-5
