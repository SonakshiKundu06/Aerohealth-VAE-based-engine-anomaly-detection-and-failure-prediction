"""AeroHealth - Streamlit app.

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.inference import AeroHealth, models_available

st.set_page_config(page_title="AeroHealth", page_icon="✈️", layout="wide")

RISK_COLORS = {"Low": "#4caf50", "Medium": "#f0b429", "High": "#ef5350"}
ACCENT = "#5aa9e6"
ALERT = "#ef5350"
MUTED = "#9aa5b1"
DATASETS = {
    "Test engines (unseen, official split)": "test",
    "Validation engines (held out from training)": "val",
    "Training engines": "train",
}


# ------------------------------------------------------------------ data / model loading
@st.cache_resource(show_spinner="Loading models...")
def load_system():
    return AeroHealth()


@st.cache_data(show_spinner="Scoring engines with the VAE and XGBoost models...")
def load_scored(kind: str) -> pd.DataFrame:
    system = load_system()
    if kind == "test":
        df = pd.read_csv(C.TEST_PROCESSED)
    else:
        df = pd.read_csv(C.TRAIN_PROCESSED)
        df = df[df["split"] == kind].drop(columns="split")
    return system.score_dataframe(df)


def sensor_name(s: str) -> str:
    return f"Sensor {s[1:]}"


def sensor_option(s: str) -> str:
    return f"{sensor_name(s)} - {C.SENSOR_DESCRIPTIONS[s].split(' - ')[1]}"


def base_layout(fig, title=None, height=340, xtitle=None, ytitle=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title=xtitle,
        yaxis_title=ytitle,
        hovermode="x unified",
    )
    return fig


def add_cycle_marker(fig, cycle):
    fig.add_vline(x=cycle, line_dash="dash", line_color=ALERT, line_width=1.5,
                  annotation_text=f"Cycle {cycle}", annotation_position="top")


# ------------------------------------------------------------------ guard
if not models_available():
    st.title("✈️ AeroHealth")
    st.error("Trained models were not found in `models/`.")
    st.markdown(
        "Train them once, then reload this page:\n\n"
        "```bash\npython -m src.preprocessing\npython -m src.train_vae\npython -m src.train_rul_model\n```"
    )
    st.stop()

system = load_system()

# ------------------------------------------------------------------ sidebar: selection
st.sidebar.title("✈️ AeroHealth")
st.sidebar.caption("Explainable VAE-based engine anomaly detection and failure-risk prediction")
dataset_label = st.sidebar.radio("Engine set", list(DATASETS), index=0)
kind = DATASETS[dataset_label]
scored = load_scored(kind)

engines = sorted(scored["unit"].unique().tolist())
engine = st.sidebar.selectbox("Engine", engines, index=0)
eng = scored[scored["unit"] == engine].reset_index(drop=True)
max_cycle = int(eng["cycle"].max())
cycle = st.sidebar.slider("Operational cycle", 1, max_cycle, max_cycle, key=f"cycle_{kind}_{engine}")

if kind == "test":
    st.sidebar.info(
        f"Test engine histories stop before failure. This engine has {max_cycle} recorded cycles; "
        f"predictions at the final cycle are what the official benchmark evaluates."
    )
elif kind == "train":
    st.sidebar.warning("These engines were used to train the models, so results look better than on unseen engines.")

snap = system.snapshot(scored, engine, cycle)
risk_color = RISK_COLORS[snap["risk"]]

# ------------------------------------------------------------------ header
st.title("AeroHealth")
st.caption(f"{dataset_label} · Engine {engine} · Cycle {cycle} of {max_cycle}")

tab_monitor, tab_viz, tab_explain = st.tabs(["Engine Monitor", "Sensor Visualisation", "Anomaly Explanation"])

# ------------------------------------------------------------------ 1. Engine Monitor
with tab_monitor:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        delta = None
        if snap["true_rul"] is not None:
            delta = f"true RUL {snap['true_rul']:.0f}"
        st.metric("Predicted Remaining Useful Life", f"{snap['predicted_rul']:.0f} cycles",
                  delta=delta, delta_color="off")
    with c2:
        st.markdown("**Failure risk**")
        st.markdown(
            f"<div style='font-size:2.1rem;font-weight:700;color:{risk_color};line-height:1.2'>"
            f"{snap['risk']}</div>"
            f"<div style='color:{MUTED};font-size:0.85rem'>High ≤ {C.HIGH_RISK_MAX} · "
            f"Medium {C.HIGH_RISK_MAX + 1}-{C.MEDIUM_RISK_MAX} · Low &gt; {C.MEDIUM_RISK_MAX} cycles</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.metric("Current anomaly score", f"{snap['anomaly_score']:.2f}",
                  delta=f"threshold {snap['anomaly_threshold']:.2f}", delta_color="off")
    with c4:
        st.markdown("**Condition**")
        cond_color = ALERT if snap["is_anomalous"] else RISK_COLORS["Low"]
        cond_text = "Anomalous" if snap["is_anomalous"] else "Normal"
        st.markdown(
            f"<div style='font-size:2.1rem;font-weight:700;color:{cond_color};line-height:1.2'>"
            f"{cond_text}</div>"
            f"<div style='color:{MUTED};font-size:0.85rem'>VAE reconstruction error vs. healthy threshold</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.subheader("System output")
        top_txt = ", ".join(s[1:] for s in snap["top_sensors"]) if snap["is_anomalous"] else "None"
        st.markdown(
            f"- **Engine:** {snap['engine']}\n"
            f"- **Current cycle:** {snap['cycle']}\n"
            f"- **Predicted RUL:** {snap['predicted_rul']:.0f} cycles\n"
            f"- **Failure risk:** :{'red' if snap['risk'] == 'High' else 'orange' if snap['risk'] == 'Medium' else 'green'}"
            f"[**{snap['risk']}**]\n"
            f"- **Anomaly status:** {snap['anomaly_status']}\n"
            f"- **Primary anomaly contributors:** {('Sensors ' + top_txt) if snap['is_anomalous'] else 'None'}"
        )
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eng["cycle"], y=eng["rul_pred"], name="Predicted RUL",
                                 line=dict(color=ACCENT, width=2)))
        if "RUL" in eng:
            fig.add_trace(go.Scatter(x=eng["cycle"], y=eng["RUL"].clip(upper=C.RUL_CAP),
                                     name=f"True RUL (capped at {C.RUL_CAP})",
                                     line=dict(color=MUTED, width=1.5, dash="dot")))
        fig.add_hrect(y0=0, y1=C.HIGH_RISK_MAX, fillcolor=RISK_COLORS["High"], opacity=0.08, line_width=0)
        fig.add_hrect(y0=C.HIGH_RISK_MAX, y1=C.MEDIUM_RISK_MAX, fillcolor=RISK_COLORS["Medium"],
                      opacity=0.08, line_width=0)
        add_cycle_marker(fig, cycle)
        base_layout(fig, "Predicted remaining useful life over the engine's history", 320,
                    "Operational cycle", "RUL (cycles)")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 2. Sensor Visualisation
with tab_viz:
    sensor = st.selectbox("Sensor", system.sensors, format_func=sensor_option,
                          index=system.sensors.index(snap["top_sensors"][0]) if snap["is_anomalous"] else 0,
                          key=f"sensor_{kind}_{engine}")
    col_a, col_b = st.columns(2)

    with col_a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eng["cycle"], y=eng[sensor], name=sensor_name(sensor),
                                 line=dict(color=ACCENT, width=1.5)))
        cur = eng[eng["cycle"] == cycle]
        fig.add_trace(go.Scatter(x=cur["cycle"], y=cur[sensor], mode="markers", name="Current cycle",
                                 marker=dict(color=ALERT, size=11, line=dict(color="white", width=1.5))))
        add_cycle_marker(fig, cycle)
        base_layout(fig, f"{C.SENSOR_DESCRIPTIONS[sensor]}", 360, "Operational cycle", "Sensor reading (raw units)")
        st.plotly_chart(fig, width="stretch")

    with col_b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eng["cycle"], y=eng["anomaly_score"], name="VAE anomaly score",
                                 line=dict(color=ACCENT, width=1.5)))
        fig.add_hline(y=snap["anomaly_threshold"], line_dash="dash", line_color=ALERT,
                      annotation_text="Anomaly threshold", annotation_position="top left")
        flagged = eng[eng["is_anomalous"]]
        fig.add_trace(go.Scatter(x=flagged["cycle"], y=flagged["anomaly_score"], mode="markers",
                                 name="Above threshold", marker=dict(color=ALERT, size=4)))
        add_cycle_marker(fig, cycle)
        fig.update_yaxes(type="log")
        base_layout(fig, "Anomaly-score progression", 360, "Operational cycle", "Anomaly score (log scale)")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Compare several sensors (standardised, 0 = normal healthy level)"):
        picks = st.multiselect("Sensors", system.sensors, default=snap["top_sensors"],
                               format_func=sensor_name, key=f"multi_{kind}_{engine}")
        if picks:
            fig = go.Figure()
            for s in picks:
                fig.add_trace(go.Scatter(x=eng["cycle"], y=eng[f"z_{s}"], name=sensor_name(s), mode="lines"))
            add_cycle_marker(fig, cycle)
            base_layout(fig, None, 340, "Operational cycle", "Standard deviations from healthy mean")
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 3. Anomaly Explanation
with tab_explain:
    if snap["is_anomalous"]:
        st.error(snap["explanation"])
    else:
        st.success(snap["explanation"])

    sensors = system.sensors
    err = np.array([eng.loc[eng["cycle"] == cycle, f"err_{s}"].iloc[0] for s in sensors])
    contrib = np.array([snap["contributions"][s] for s in sensors])
    top = set(snap["top_sensors"]) if snap["is_anomalous"] else set()
    colors = [ALERT if s in top else ACCENT for s in sensors]
    labels = [sensor_name(s) for s in sensors]

    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure(go.Bar(x=labels, y=err, marker_color=colors,
                               hovertemplate="%{x}<br>squared error %{y:.3f}<extra></extra>"))
        base_layout(fig, "Per-sensor reconstruction error", 340, None, "Squared error (standardised units)")
        st.plotly_chart(fig, width="stretch")
    with col_b:
        fig = go.Figure(go.Bar(x=labels, y=contrib, marker_color=colors,
                               hovertemplate="%{x}<br>%{y:.1f}x its normal error<extra></extra>"))
        fig.add_hline(y=1, line_dash="dot", line_color=MUTED, annotation_text="normal level")
        base_layout(fig, "Anomaly contribution (error relative to each sensor's healthy norm)", 340, None,
                    "× normal error")
        st.plotly_chart(fig, width="stretch")
    if snap["is_anomalous"]:
        st.caption("Red bars are the top contributing sensors. Ranking uses the right-hand chart, so "
                   "intrinsically noisy sensors do not always dominate.")

    z = np.array([eng.loc[eng["cycle"] == cycle, f"z_{s}"].iloc[0] for s in sensors])
    rec = np.array([eng.loc[eng["cycle"] == cycle, f"rec_{s}"].iloc[0] for s in sensors])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=z, name="Original (observed)", marker_color=ACCENT))
    fig.add_trace(go.Bar(x=labels, y=rec, name="VAE reconstruction (expected healthy)", marker_color=MUTED))
    fig.update_layout(barmode="group")
    base_layout(fig, "Original vs. reconstructed sensor values", 360, None, "Standard deviations from healthy mean")
    st.plotly_chart(fig, width="stretch")

    raw_orig = eng.loc[eng["cycle"] == cycle, sensors].iloc[0].values
    raw_rec = system.scaler.inverse_transform(rec.reshape(1, -1))[0]
    table = pd.DataFrame({
        "Sensor": labels,
        "Description": [C.SENSOR_DESCRIPTIONS[s].split(" - ")[1] for s in sensors],
        "Original": raw_orig,
        "Expected (VAE)": raw_rec,
        "Difference": raw_orig - raw_rec,
        "× normal error": contrib,
    }).sort_values("× normal error", ascending=False)
    st.subheader("Values in original sensor units")
    st.dataframe(
        table.style.format({"Original": "{:.2f}", "Expected (VAE)": "{:.2f}", "Difference": "{:+.2f}",
                            "× normal error": "{:.1f}"}),
        width="stretch", hide_index=True,
    )
