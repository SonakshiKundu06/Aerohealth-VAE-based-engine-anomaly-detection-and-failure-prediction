import numpy as np

from src import anomaly_detection as AD


def test_score_is_mean_squared_error():
    X = np.array([[1.0, 2.0, 3.0]])
    X_hat = np.array([[1.0, 0.0, 3.0]])
    err = AD.per_sensor_error(X, X_hat)
    assert err.tolist() == [[0.0, 4.0, 0.0]]
    assert AD.anomaly_score(err)[0] == 4.0 / 3


def test_threshold_is_percentile_of_healthy_scores():
    scores = np.arange(1, 101, dtype=float)
    assert AD.select_threshold(scores, 95) == np.percentile(scores, 95)
    flags = AD.is_anomalous(np.array([1.0, 99.0]), AD.select_threshold(scores, 95))
    assert flags.tolist() == [False, True]


def test_top_sensors_use_baseline_normalised_contribution():
    err_row = np.array([5.0, 4.0, 1.0, 0.5])
    baselines = np.array([5.0, 0.4, 0.5, 0.5])   # sensor 2 is normally quiet -> biggest contributor
    contrib = AD.contributions(err_row, baselines)
    sensors = ["s2", "s3", "s4", "s7"]
    assert AD.top_abnormal_sensors(contrib, sensors, k=2) == ["s3", "s4"]


def test_explanation_text():
    txt = AD.explain(True, ["s4", "s11", "s15"], {"s4": 30.0, "s11": 20.0, "s15": 10.0})
    assert "Sensors 4, 11 and 15" in txt and "Abnormal engine behaviour has been detected" in txt
    assert "within the normal range" in AD.explain(False, [], {})


def test_threshold_roundtrip(tmp_path):
    p = tmp_path / "t.json"
    AD.save_threshold(1.5, np.array([0.1, 0.2]), ["s2", "s3"], 99.0, p)
    d = AD.load_threshold(p)
    assert d["threshold"] == 1.5 and d["sensors"] == ["s2", "s3"]
