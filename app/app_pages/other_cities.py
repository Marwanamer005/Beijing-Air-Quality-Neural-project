"""Other cities: how the Beijing-trained light model does on a dataset it never saw.

Reads results/transfer_results.csv and results/light_model_beijing.csv, written by
    python -m src.transfer --train-light
    python -m src.transfer --evaluate
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "transfer_results.csv"
BEIJING = ROOT / "results" / "light_model_beijing.csv"
MODELS = ["Zero-shot (Beijing light model)", "Retrained on this city", "Persistence"]

st.title("Other cities", anchor=False)
st.caption("Does a model trained only on our Beijing data work on new data? New dataset: UCI "
           "“PM2.5 Data of Five Chinese Cities” (US consulate monitors, 2010–2015). It has PM2.5 and weather "
           "but not the other pollutants, so this uses the light model (16 inputs). Every score is on the last "
           "15 % of each city's hours.")

if not RESULTS.exists():
    st.warning("No results yet. Put the five CSVs in data/raw/five_cities/ and run "
               "`python -m src.transfer --train-light` then `python -m src.transfer --evaluate`.",
               icon=":material/info:")
    st.stop()

res = pd.read_csv(RESULTS)
res["city"] = res["dataset"].str.replace("Five Cities: ", "", regex=False)
wide = res.pivot_table(index="city", columns="model", values="MAE").reindex(columns=MODELS)
wide = wide.reindex([c for c in ["Beijing", "Shanghai", "Guangzhou", "Chengdu", "Shenyang"] if c in wide.index])

zs, pers = wide[MODELS[0]], wide[MODELS[2]]
better = int((zs < pers).sum())
with st.container(horizontal=True):
    st.metric("Cities where zero-shot beats persistence", f"{better} of {len(wide)}", border=True)
    st.metric("Mean MAE, zero-shot", f"{zs.mean():.1f} µg/m³", f"{zs.mean() - pers.mean():+.1f} vs persistence",
              delta_color="inverse", border=True)
    st.metric("Mean MAE, retrained per city", f"{wide[MODELS[1]].mean():.1f} µg/m³",
              f"{wide[MODELS[1]].mean() - pers.mean():+.1f} vs persistence", delta_color="inverse", border=True)

chart = wide.reset_index().melt(id_vars="city", var_name="model", value_name="MAE")
st.echarts_chart({
    "tooltip": {"trigger": "axis"},
    "legend": {"top": 0},
    "grid": {"left": 50, "right": 16, "top": 40, "bottom": 30},
    "xAxis": {"type": "category", "data": list(wide.index)},
    "yAxis": {"type": "value", "name": "Test MAE (µg/m³)"},
    "series": [{"name": m, "type": "bar", "data": [round(v, 1) for v in wide[m]],
                "itemStyle": {"color": c}} for m, c in zip(MODELS, ["#8fd0ff", "#4a7fb0", "#5f6b7a"])],
}, height=340, alt="Test MAE per city for zero-shot, retrained and persistence")

st.subheader("All numbers", anchor=False)
show = res[["city", "period", "test_from", "model", "MAE", "RMSE", "R2", "macro_F1_EPA", "MAE_high", "windows"]]
st.dataframe(show, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["MAE", "RMSE", "R2", "macro_F1_EPA", "MAE_high"]},
             alt="Transfer results table")

if BEIJING.exists():
    bj = pd.read_csv(BEIJING)
    st.subheader("What the light model gives up on our own Beijing test set", anchor=False)
    st.caption("Full model (34 inputs, seed 44) test MAE is 34.2 µg/m³ (33.8 as the 3-seed mean). "
               "The light model drops PM10, SO2, NO2, CO, O3, the station and the New Year flag.")
    st.dataframe(bj, hide_index=True, width="stretch", alt="Light model on Beijing")
