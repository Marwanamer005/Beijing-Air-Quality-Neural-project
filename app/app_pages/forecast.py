"""Page "Try your own data": one PM2.5 forecast 6 hours ahead from 24 raw hourly rows (Milestone 4, section 11).

Opened from app/demo_app.py (streamlit run app/demo_app.py).

The app contains no forecasting logic. It only calls src/predict.py, so the
preprocessing is exactly the one used in training and tested in section 10.
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import predict as pr                                     # noqa: E402

SAMPLE_FILE = ROOT / "app" / "sample_window.csv"
BAND_COLORS = {"Good": "#2e9e4f", "Moderate": "#e0b400", "Sensitive groups": "#f08a00",
               "Unhealthy": "#d9361e", "Very unhealthy": "#8f3f97", "Hazardous": "#7e0023"}

st.title("Try your own data", anchor=False)
st.caption("Input: 24 (or more) hourly rows of one station. Our Beijing PRSA format uses the full model "
           "(34 inputs). Any other data with PM2.5 + weather, such as the UCI Five Cities files, uses the light "
           "model (16 inputs). Both were trained only on our Beijing data.")


@st.cache_resource
def warm_up():
    """Load scalers and network once, so the first click is not slow."""
    art = pr.load_artifacts()
    pr.get_model(art)
    return art


warm_up()

source = st.radio("Input", ["Sample window (included in the project)", "Upload a CSV file"])
window = None
if source.startswith("Sample"):
    window = pd.read_csv(SAMPLE_FILE)
else:
    uploaded = st.file_uploader("CSV with consecutive hourly rows of ONE station (the last 24 are used)", type="csv")
    if uploaded is not None:
        window = pd.read_csv(uploaded)                   # same reader as Milestone 2: "NA" becomes missing

if window is not None:
    window = window.tail(24).reset_index(drop=True)          # the model reads the last 24 hours
    with st.expander("Show the 24 input rows"):
        st.dataframe(window, width="stretch")

    try:
        result = pr.predict_auto(window)
    except pr.InputError as err:                         # the message is written for the user (section 10.5)
        st.error(f"Input problem: {err}")
    else:
        band = result["epa_band"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Forecast PM2.5", f"{result['pm25_pred']:.1f} µg/m³")
        c2.metric(f"{int(result['interval_level'] * 100)} % interval",
                  f"{result['interval_low']:.1f} to {result['interval_high']:.1f}")
        c3.markdown(f"**EPA band**<br><span style='color:{BAND_COLORS[band]};font-size:1.6rem'>"
                    f"{band}</span>", unsafe_allow_html=True)
        st.write(f"Station **{result['station']}**, last input hour {result['last_input_time']}, "
                 f"forecast for **{result['target_time']}**.")
        if result.get("model") == "light":
            st.info("This file doesn't have all our Beijing columns, so the **light model** was used "
                    "(PM2.5 + weather only, trained on our Beijing data). See the *Other cities* page for how "
                    "well it does on data it never saw.", icon=":material/info:")
        else:
            st.caption("Model used: full model (34 inputs).")
        if result["filled_values"]:
            st.info(f"{result['filled_values']} missing values inside the window were filled "
                    "with the same short-gap rules as in training.")

        # chart: the 24 input hours and the forecast with its interval
        times = pd.to_datetime(window[["year", "month", "day", "hour"]])
        target = pd.Timestamp(result["target_time"])
        pm_col = "PM2.5" if "PM2.5" in window.columns else "PM_US Post"
        hist = pd.DataFrame({"time": times, "pm": window[pm_col].to_numpy(), "series": "PM2.5 input (24 h)"})
        fc = pd.DataFrame({"time": [target], "pm": [result["pm25_pred"]], "low": [result["interval_low"]],
                           "high": [result["interval_high"]], "series": ["Forecast and 80 % interval"]})
        color = alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                          scale=alt.Scale(domain=["PM2.5 input (24 h)", "Forecast and 80 % interval"],
                                          range=["#8fd0ff", "#ff7b6b"]))
        x = alt.X("time:T", title=None)
        y = alt.Y("pm:Q", title="PM2.5 (µg/m³)")
        line = alt.Chart(hist).mark_line(point=True).encode(x, y, color)
        bar = alt.Chart(fc).mark_rule(strokeWidth=2).encode(x, alt.Y("low:Q"), alt.Y2("high:Q"), color)
        dot = alt.Chart(fc).mark_point(filled=True, size=90, shape="square").encode(x, y, color)
        st.altair_chart((line + bar + dot).properties(height=300), width="stretch",
                        alt="PM2.5 over the 24 input hours and the 6-hour-ahead forecast with its interval")
        st.caption("The interval is built from validation errors only. On the test set it held "
                   "the real value in 72.3 % of windows (target 80 %), so treat it as a guide.")
