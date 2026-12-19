"""PM2.5 forecast app (AIE231). Run from the project folder:

    streamlit run app/demo_app.py

Three pages (listed in the side menu):
  Dashboard          - replay of the final model's test-set forecasts for all 12 stations
  Try your own data  - one forecast from 24 raw hourly rows (sample or upload), through src/predict.py
  Other cities       - how the Beijing-trained light model does on the UCI Five Cities data
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="PM2.5 forecast", page_icon=":material/air:", layout="wide")

PAGES = [
    st.Page(HERE / "app_pages" / "dashboard.py", title="Dashboard", icon=":material/map:", default=True),
    st.Page(HERE / "app_pages" / "forecast.py", title="Try your own data", icon=":material/upload_file:",
            url_path="forecast"),
    st.Page(HERE / "app_pages" / "other_cities.py", title="Other cities", icon=":material/travel_explore:",
            url_path="other_cities"),
]

# No top bar: the pages are listed in a side menu instead.
# The dashboard draws its own side menu (inside haze.html); the other two pages use Streamlit's sidebar.
page = st.navigation(PAGES, position="hidden")
if page.title != "Dashboard":
    with st.sidebar:
        st.caption("Pages")
        for p in PAGES:
            st.page_link(p)
page.run()
