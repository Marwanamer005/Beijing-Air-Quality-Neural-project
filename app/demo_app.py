"""Streamlit demo: PM2.5 forecast 6 hours ahead (AIE231 Milestone 4, section 11).

Run from the project folder:   streamlit run app/demo_app.py

The app contains no forecasting logic. It only calls src/predict.py, so the
preprocessing is exactly the one used in training and tested in section 10.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import predict as pr                                     # noqa: E402

SAMPLE_FILE = ROOT / "app" / "sample_window.csv"
BAND_COLORS = {"Good": "#2e9e4f", "Moderate": "#e0b400", "Sensitive groups": "#f08a00",
               "Unhealthy": "#d9361e", "Very unhealthy": "#8f3f97", "Hazardous": "#7e0023"}

st.set_page_config(page_title="PM2.5 forecast", layout="centered")
st.title("PM2.5 forecast, 6 hours ahead")
st.caption("Input: the last 24 hourly rows of one Beijing station, in the original PRSA format. "
           "Model: GRU, 64 units, weighted MSE (Milestone 4).")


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
    uploaded = st.file_uploader("CSV with 24 consecutive hourly rows of ONE station", type="csv")
    if uploaded is not None:
        window = pd.read_csv(uploaded)                   # same reader as Milestone 2: "NA" becomes missing

if window is not None:
    with st.expander("Show the 24 input rows"):
        st.dataframe(window, width="stretch")

    try:
        result = pr.predict(window)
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
        if result["filled_values"]:
            st.info(f"{result['filled_values']} missing values inside the window were filled "
                    "with the same short-gap rules as in training.")

        # chart: the 24 input hours and the forecast with its interval
        times = pd.to_datetime(window[["year", "month", "day", "hour"]])
        target = pd.Timestamp(result["target_time"])
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(times, window["PM2.5"], marker="o", ms=3, label="PM2.5 input (24 h)")
        ax.errorbar([target], [result["pm25_pred"]],
                    yerr=[[result["pm25_pred"] - result["interval_low"]],
                          [result["interval_high"] - result["pm25_pred"]]],
                    fmt="s", color="tab:red", capsize=5, label="forecast and interval")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend(loc="upper left")
        fig.autofmt_xdate()
        st.pyplot(fig)
        st.caption("The interval is built from validation errors only. On the test set it held "
                   "the real value in 72.3 % of windows (target 80 %), so treat it as a guide.")
