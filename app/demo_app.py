"""PM2.5 forecast app (AIE231). Run from the project folder:

    streamlit run app/demo_app.py

Three pages:
  Dashboard          - replay of the final model's test-set forecasts for all 12 stations
  Try your own data  - one forecast from 24 raw hourly rows (sample or upload), through src/predict.py
  Other cities       - how the Beijing-trained light model does on the UCI Five Cities data
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="PM2.5 forecast", page_icon=":material/air:", layout="wide")

page = st.navigation([
    st.Page(HERE / "app_pages" / "dashboard.py", title="Dashboard", icon=":material/map:", default=True),
    st.Page(HERE / "app_pages" / "forecast.py", title="Try your own data", icon=":material/upload_file:"),
    st.Page(HERE / "app_pages" / "other_cities.py", title="Other cities", icon=":material/travel_explore:"),
], position="top")
page.run()
