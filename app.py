"""Streamlit app: predict a green-flag F1 lap time from race conditions."""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = Path("models/lap_model.joblib")
OPTIONS_PATH = Path("models/options.json")


@st.cache_resource
def load_model():
    """Load the trained model once and reuse it."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_options():
    """Load the dropdown choices saved during training."""
    return json.loads(OPTIONS_PATH.read_text())


st.set_page_config(page_title="F1 Lap Time Predictor", page_icon="🏎️", layout="wide")
model = load_model()
opts = load_options()

st.title("🏎️ F1 Lap Time Predictor")
st.caption("Predicts a green-flag lap time from race conditions, trained on 2024 and 2025 race data from FastF1.")

st.sidebar.header("Race conditions")
event = st.sidebar.selectbox("Track / Grand Prix", opts["events"])
driver = st.sidebar.selectbox("Driver", opts["drivers"])
team = opts["driver_team"].get(driver, opts["teams"][0])
compound = st.sidebar.selectbox("Tyre compound", opts["compounds"])
tyre_age = st.sidebar.slider("Tyre age (laps)", 0, opts["max_tyre_age"], 5)
lap_number = st.sidebar.slider("Current lap", 1, opts["max_laps"], 20)
laps_remaining = st.sidebar.slider("Laps remaining in race", 0, opts["max_laps"], 40)


def predict_lap(age, lap, remaining):
    """Predict one lap time using the current sidebar choices."""
    row = pd.DataFrame([{
        "TyreAge": age,
        "LapNumber": lap,
        "LapsRemaining": remaining,
        "Compound": compound,
        "Driver": driver,
        "Team": team,
        "Event": event,
    }])
    return float(model.predict(row)[0])


prediction = predict_lap(tyre_age, lap_number, laps_remaining)
minutes, seconds = divmod(prediction, 60)

col1, col2 = st.columns(2)
col1.metric("Predicted lap time", f"{int(minutes)}:{seconds:06.3f}")
col2.metric("Driver · Team", f"{driver} · {team}")

ages = list(range(0, opts["max_tyre_age"] + 1))
curve = [predict_lap(a, lap_number, laps_remaining) for a in ages]

fig = go.Figure(go.Scatter(x=ages, y=curve, mode="lines+markers", name="Predicted"))
fig.add_vline(x=tyre_age, line_dash="dash", annotation_text="Current tyre age")
fig.update_layout(
    title="Predicted lap time vs tyre age (same race conditions)",
    xaxis_title="Tyre age (laps)",
    yaxis_title="Lap time (s)",
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Estimates for green-flag laps. Ignores traffic, weather changes, safety cars, "
    "and strategy decisions. Sector times and speed trap are excluded to avoid data leakage."
)

st.divider()
st.subheader("What the data shows")
st.image(
    "notebooks/degradation.png",
    caption="Average lap time by tyre age, 2024 and 2025 races (green-flag laps)",
)

c1, c2, c3 = st.columns(3)
c1.metric("Best model", "Linear Regression")
c2.metric("Mean error (MAE)", "1.84 s")
c3.metric("R²", "0.91")
st.caption("Compared against Ridge, Hist Gradient Boosting, and Random Forest using race-level cross-validation.")