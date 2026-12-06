# ✈️ AeroHealth

**Explainable VAE-based engine anomaly detection and failure-risk prediction**

AeroHealth watches turbofan engine sensor data and answers three questions for any engine at any cycle:

1. **Is the engine behaving abnormally?** A Variational Autoencoder (VAE) trained on healthy engines flags readings it cannot reconstruct.
2. **Which sensors are responsible?** Per-sensor reconstruction error explains every alert.
3. **How long until failure, and how risky is it?** An XGBoost model predicts Remaining Useful Life (RUL), which becomes a **Low / Medium / High** risk band.

Built on NASA's **C-MAPSS FD001** turbofan degradation dataset, with an interactive **Streamlit** dashboard.

![Engine Monitor](docs/images/engine_monitor.png)
<sub>Test engine 56 at its final recorded cycle: predicted RUL 12 cycles (true RUL 15), High risk, anomaly detected.</sub>

---

## Highlights

| | |
|---|---|
| **RUL error (100 unseen test engines)** | **MAE 12.8 cycles · RMSE 17.9** (mean-predictor baseline: 34.8 / 42.1) |
| **Correct risk band** | **82%** of test engines |
| **False alarms on healthy cycles** | **1%** |
| **Anomalies caught in the last 25 cycles before failure** | **92%** (ROC-AUC 0.97) |
| **Models** | 2 trained models (VAE + XGBoost); risk band derived from predicted RUL |

---

## Demo

### 1. Engine Monitor
Predicted remaining life, failure-risk band, current anomaly score and condition, plus the predicted-vs-true RUL curve over the engine's history. The shaded bands mark the Medium (amber) and High (red) risk zones.

![Engine Monitor](docs/images/engine_monitor.png)

### 2. Sensor Visualisation
Pick any of the 12 sensors to see how it drifts as the engine wears, next to the VAE anomaly score over time. The score stays under the threshold while the engine is healthy, then climbs and crosses it as degradation sets in. A red dashed line marks the selected cycle.

![Sensor Visualisation](docs/images/sensor_visualisation.png)

### 3. Anomaly Explanation
A plain-language explanation of the alert, raw per-sensor reconstruction error, and each sensor's error relative to its own healthy baseline (so naturally noisy sensors don't always rank first). Red bars are the top contributors. Here, sensors 7, 11 and 12 (HPC outlet pressures and fuel-flow ratio) are 13–14× their normal error, which fits the compressor-degradation fault in FD001.

![Anomaly Explanation](docs/images/anomaly_explanation.png)

---

## How it works

```
NASA C-MAPSS FD001 ──► Clean & scale ──► VAE (healthy cycles) ──► anomaly score + per-sensor error
  100 train engines     7 flat sensors       12 → 32 → 16 → 4 → 16 → 32 → 12        │
  100 test engines      dropped, 12 kept                                            ▼
  21 sensors            split by engine     sensors + rolling means + slopes ──► XGBoost ──► RUL ──► risk band
                                                                                              │
                                                                                     Streamlit dashboard
```

### 1. Data preparation
- Records are sorted by engine and cycle and checked for duplicates and missing values.
- **7 sensors with no variation are dropped**. Of the rest, the **12 most correlated with RUL** (Spearman) are kept.
- **Engine-level split:** 80 training and 20 validation engines, so no engine appears on both sides (prevents data leakage).
- Sensors are standardised against **healthy training cycles**, so a value of 3 means "3 standard deviations from normal".
- The RUL target is **capped at 125 cycles**, the standard for C-MAPSS, because early-life wear isn't visible in the sensors.

### 2. VAE anomaly detection
- Trained only on healthy cycles (RUL > 100) to learn what normal sensor behaviour looks like.
- **Anomaly score** = mean squared reconstruction error across the 12 sensors.
- **Threshold** = 99th percentile of healthy validation scores, which gives about 1% false alarms by design.
- `tanh` activations and β = 1 (full KL weight). With ReLU and a small KL weight, the VAE learned to reconstruct degraded data too well. Switching raised ROC-AUC (RUL ≤ 50) from **0.74 to 0.89** (see `notebooks/02_model_experiments.ipynb`).
- At inference the latent mean is used, so scores are deterministic.

### 3. RUL prediction (XGBoost)
39 features for each cycle:
- the 12 scaled sensors
- 5-cycle rolling means
- 10-cycle trend slopes
- cycle number
- the VAE anomaly score and its rolling mean

All features are causal (they use only past and current cycles). Predictions are clipped to 0–125.

### 4. Failure-risk band
| Predicted RUL | Risk |
|---|---|
| ≤ 30 cycles | 🔴 High |
| 31–60 cycles | 🟠 Medium |
| > 60 cycles | 🟢 Low |

The band is derived from predicted RUL, so no separate classifier can contradict the RUL prediction.

---

## Results

| Task | Evaluation set | Result |
|---|---|---|
| RUL | 100 official test engines, last cycle (true RUL capped at 125) | **MAE 12.8, RMSE 17.9** |
| RUL | 20 held-out validation engines, all cycles | MAE 9.9, RMSE 14.9 |
| Risk band | 100 official test engines, last cycle | 82% correct |
| Anomaly detection | 20 held-out engines, all cycles | 1.0% false alarms · recall 92% at RUL ≤ 25, 61% at RUL ≤ 50 · ROC-AUC 0.97 (RUL ≤ 25), 0.89 (RUL ≤ 50) |

Full metrics are in [`artifacts/metrics.json`](artifacts/metrics.json). Report figures are in [`artifacts/figures/`](artifacts/figures/).

<p align="center">
  <img src="artifacts/figures/rul_predictions.png" width="49%" alt="RUL predictions">
  <img src="artifacts/figures/anomaly_scores.png" width="49%" alt="Anomaly scores">
</p>

> **Note on the anomaly labels:** the "degraded" ground truth is a proxy (RUL ≤ 100). Detection is naturally weaker 50–100 cycles before failure, where degradation is still subtle. With that broad label, overall recall is 33% (ROC-AUC 0.73). That's why recall is reported at tighter RUL levels.

---

## Quick start

```bash
cd aerohealth
pip install -r requirements.txt
streamlit run app.py
```

Trained models and processed data are included, so the app runs without retraining. Open `http://localhost:8501`.

> **Tip:** if you already have older versions of XGBoost or scikit-learn installed, upgrade them:
> `pip install --upgrade "xgboost>=3.4" "scikit-learn>=1.9"`

### Re-running the pipeline

```bash
# put train_FD001.txt, test_FD001.txt and RUL_FD001.txt in data/raw/  (see data/README.md)
python -m src.preprocessing     # clean, select sensors, scale, engine-level split, RUL target
python -m src.train_vae         # VAE + anomaly threshold + detector metrics
python -m src.train_rul_model   # XGBoost + RUL metrics + figures
python -m pytest -q             # 20 tests
```

---

## Project structure

```
aerohealth/
├── app.py                      # Streamlit dashboard (3 tabs)
├── .streamlit/config.toml      # theme
├── src/
│   ├── config.py               # paths and hyperparameters
│   ├── data_loader.py          # read raw C-MAPSS files
│   ├── preprocessing.py        # cleaning, sensor selection, scaling, split, RUL target
│   ├── vae_model.py            # VAE (Keras 3)
│   ├── anomaly_detection.py    # scoring, threshold, per-sensor explanations
│   ├── feature_engineering.py  # rolling means and trend slopes
│   ├── train_vae.py            # VAE training and evaluation
│   ├── train_rul_model.py      # XGBoost training and evaluation
│   ├── evaluation.py           # metrics and report figures
│   └── inference.py            # end-to-end scoring used by the app
├── models/                     # scaler, selected sensors, VAE, threshold, XGBoost (.json)
├── data/processed/             # processed train and test CSVs
├── artifacts/                  # metrics.json and figures
├── notebooks/                  # data exploration and model experiments
├── tests/                      # pytest suite
└── docs/images/                # README screenshots
```

---

## Tech stack
Python · TensorFlow / Keras 3 · XGBoost · scikit-learn · pandas · NumPy · Streamlit · Plotly · Matplotlib · pytest

---

## Limitations and next steps
- FD001 is **simulated**, with a single operating condition and a single fault mode. The models are not validated on real fleets.
- Anomaly scores are computed per cycle and are noisy. Read the trend, not a single spike.
- **Next:** validate on FD002–FD004 (multiple operating conditions and fault modes), try sequence models (LSTM / Transformer), and deploy on Streamlit Community Cloud.

## Dataset
A. Saxena, K. Goebel, D. Simon and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, PHM 2008. NASA Prognostics Center of Excellence: Turbofan Engine Degradation Simulation Data Set (C-MAPSS).
