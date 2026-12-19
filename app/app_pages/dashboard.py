"""Dashboard: the final model's forecasts on the test period (Sep 2016 - Feb 2017), all 12 stations.

The picture and panels are one HTML page (app/dashboard/haze.html). Python only loads
results/test_predictions.csv, packs it as JSON and hands it to that page. The page does no
forecasting: every number was made by models/final_model.keras through src/evaluate.py.

Rebuild the data file:   python -m src.evaluate --predictions
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
PRED_FILE = ROOT / "results" / "test_predictions.csv"
TEMPLATE = ROOT / "app" / "dashboard" / "haze.html"
T0 = pd.Timestamp("2016-09-01 00:00")          # hour 0 of the page's time axis


@st.cache_data(show_spinner="Loading the test-set forecasts…")
def dashboard_html(pred_mtime: float, template_mtime: float) -> str:
    """Pack the forecasts per station as compact arrays and put them into the HTML template.

    Both file times are cache keys, so editing either file shows up on the next reload.
    """
    d = pd.read_csv(PRED_FILE, parse_dates=["target_time"])
    stations = {}
    for name, g in d.groupby("station"):
        hour = ((g["target_time"] - T0) / pd.Timedelta(hours=1)).astype(int)
        stations[name] = {"h": hour.tolist(),
                          "a": g["actual"].round().astype(int).tolist(),     # what really happened
                          "f": g["final"].round().astype(int).tolist(),      # forecast made 6 h earlier
                          "lo": g["low"].round().astype(int).tolist(),       # 80 % interval
                          "hi": g["high"].round().astype(int).tolist(),
                          "p": g["pm25_now"].round().astype(int).tolist()}   # persistence (value at input end)
    data = json.dumps({"st": stations}, separators=(",", ":"))
    return TEMPLATE.read_text(encoding="utf-8").replace("/*HAZE_DATA*/null", data)


# The page is the dashboard: no title above it, and it fills the window.
# .st-key-pagelinks holds hidden links to the other pages; the side menu inside haze.html clicks them.
st.html("""<style>
.block-container{padding-top:2.9rem!important;padding-bottom:0!important;padding-left:1rem!important;padding-right:1rem!important;max-width:100%!important}
.st-key-haze iframe{height:calc(100vh - 3.6rem)!important;border-radius:22px}
.st-key-pagelinks{display:none!important}
</style>""")

with st.container(key="pagelinks"):
    st.page_link("app_pages/forecast.py", label="Try your own data")
    st.page_link("app_pages/other_cities.py", label="Other cities")

if not PRED_FILE.exists():
    st.warning("results/test_predictions.csv is missing. Create it with "
               "`python -m src.evaluate --predictions` (about a minute), then reload this page.",
               icon=":material/info:")
    st.stop()

with st.container(key="haze"):
    st.iframe(dashboard_html(PRED_FILE.stat().st_mtime, TEMPLATE.stat().st_mtime), height=820,
              alt="Interactive map of Beijing with smog haze over 12 air-quality stations, and panels with the forecast")
