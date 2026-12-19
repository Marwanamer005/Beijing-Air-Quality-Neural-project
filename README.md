# Beijing air quality: forecasting PM2.5 six hours ahead

AIE231 Neural Networks course project (sequence track).

## Problem

**Who uses it.** People in Beijing who plan around the air: parents and schools deciding on outdoor activity, people with asthma or heart disease, and the city office that issues smog alerts. Six hours is enough time to move an activity indoors, take medicine or put out a warning.

**What it predicts.** From the last 24 hours at one monitoring station (6 pollutants, 6 weather variables, wind direction, time of day and season), the PM2.5 concentration (µg/m³) **6 hours later**. The forecast is also turned into the 6 US EPA bands (Good to Hazardous), because people act on the band.

**What a wrong forecast costs.** Forecasting too low during a smog episode is the expensive error: people stay outside while the air is unhealthy. Forecasting too high cancels activities for nothing and, if it happens often, people stop trusting the alerts.

- **Main metric: MAE in µg/m³ on the test set.** It is in the unit people read on a monitor, and the rare spikes (up to 999 µg/m³) do not dominate it the way they dominate RMSE.
- **Also reported:** RMSE, R², macro-F1 over the 6 EPA bands (weighs the rare dangerous bands as much as the common ones), and MAE on high-pollution hours (actual above 150.4 µg/m³), because missing heavy smog is the costly error.
- **Class imbalance:** only about 7 % of the validation windows are *Very unhealthy* or *Hazardous*. The final model uses a weighted MSE that gives polluted hours more weight; it raises validation recall on those two bands from 0.18 to 0.33 and from 0.25 to 0.40 (notebook 4, §7.1).

## Dataset

Beijing Multi-Site Air Quality, UCI Machine Learning Repository, dataset 501:
https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data (CC BY 4.0).

- 12 stations, hourly, 1 March 2013 to 28 February 2017.
- 420,768 rows, 18 columns.
- Real gaps (CO 4.9% missing, PM2.5 2.1%), impossible values, and heavy right skew (PM2.5 skew 2.0).

Split by time, never shuffled: train up to 2016-02-29, validation March to August 2016, test September 2016 to February 2017 (`configs/split.json`).
All scalers are fitted on the training split only.

## Results (test set, 46,223 windows)

| Model | MAE | RMSE | R² | macro-F1 (EPA) | MAE on hours > 150.4 |
|---|---|---|---|---|---|
| Persistence (value now = value in 6 h) | 38.40 | 65.82 | 0.562 | 0.506 | 66.87 |
| Ridge on 24 h of lags (α = 1000) | 38.60 | 63.55 | 0.591 | 0.450 | 89.49 |
| SimpleRNN, 64 units | 36.04 | 61.60 | 0.616 | 0.482 | 83.24 |
| LSTM, 64 units | 35.47 | 60.50 | 0.630 | 0.498 | 81.42 |
| GRU, 64 units | 34.93 | 59.13 | 0.646 | 0.495 | 79.73 |
| **Final: GRU 64 units, weighted MSE, mean ± std of 3 seeds** | **33.78 ± 0.39** | **56.85 ± 0.54** | **0.673 ± 0.006** | **0.525 ± 0.012** | **67.07 ± 5.08** |

- The final model beats persistence by 4.6 µg/m³ MAE (12%) and is the only model that also beats it on macro-F1.
- Weighted MSE (weight = 1 + scaled target, so high-pollution hours count more) brought the high-hour error down from 79.7 to 67.1, level with persistence.
- Most single tuning changes (learning rate, batch size, units, dropout, batch norm) moved validation MAE by less than the seed-to-seed spread (0.95 µg/m³), so they are reported as "no real difference". See notebook 4.
- Deployment: model + preprocessor + config = 268 KB; one forecast takes about 136 ms end to end on a laptop CPU (median of 100 calls).

## Other cities (bonus)

Does a model trained only on our Beijing data work on data it never saw? We used a second UCI dataset,
"PM2.5 Data of Five Chinese Cities" (US consulate monitors, 2010 to 2015). It has PM2.5 and weather but not
the other pollutants, so a **light model** was trained on our Beijing data with the 16 inputs both datasets share
(same GRU and settings as the final model). Each city is scored on its last 15 % of hours. Test MAE in µg/m³:

| City | Light model, no retraining | Persistence | Same model retrained on that city |
|---|---|---|---|
| Beijing 2010 to 2015 (other sensor, other years) | **27.77** | 31.52 | 27.28 |
| Shanghai | 18.79 | 14.03 | 13.43 |
| Guangzhou | 16.42 | 11.65 | 11.10 |
| Chengdu | 24.12 | 18.39 | 15.56 |
| Shenyang | 38.99 | 32.27 | 28.65 |

- On Beijing data from other years and another monitor, the model works without retraining: it beats persistence and is close to a model trained on that data.
- In the other four cities it is worse than persistence: it learned Beijing's pollution levels and patterns, which do not carry over. Retrained on each city, the same small model beats persistence everywhere.
- On our own Beijing test set the light model scores 36.09 (persistence 38.64 on the same windows, full model 34.2), so the extra pollutants in the full model help.
- The demo app uses the light model automatically when an uploaded CSV does not have all our Beijing columns.

## Setup

Python 3.13.

    python -m venv .venv
    .venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    python data/download_data.py      # puts the 12 station CSVs in data/raw/

## Commands

Run every command from the repository root.

| What | Command | Time on a laptop CPU |
|---|---|---|
| Clean the data and make the split | run `notebooks/milestone2_Cleaning_Splits.ipynb` | under 1 min |
| Fit the scalers, baselines | run `notebooks/milestone2_Features_Baselines.ipynb` | under 1 min |
| **Reproduce the final test table** | `python -m src.evaluate` | under 1 min |
| Retrain the final model | `python -m src.train --config configs/final_model.json` | about 3 min |
| Retrain any other run | `python -m src.train --config configs/<file>.json` | 1 to 17 min |
| One forecast from a CSV of 24 hourly rows | `python src/predict.py --input app/sample_window.csv` | seconds |
| Dashboard data (every test forecast) | `python -m src.evaluate --predictions` | about 1 min |
| Other cities: train the light model | `python -m src.transfer --train-light` | about 4 min |
| Other cities: score the 5 cities | `python -m src.transfer --evaluate` (needs the 5 CSVs in `data/raw/five_cities/`) | 5 to 10 min |
| Demo app (Dashboard, Try your own data, Other cities) | `streamlit run app/demo_app.py` | |

`python -m src.evaluate` needs `data/interim/clean.csv` (made by the cleaning notebook) and the saved models in `models/`.
It writes `results/test_metrics_reproduced.csv`, which matches the table above.

## Repository layout

| Path | What is in it |
|---|---|
| `src/data.py` | loading, cleaning, time split, leakage checks, encoding, scalers, windows |
| `src/models.py` | persistence and Ridge baselines, the recurrent models, parameter counts, losses |
| `src/train.py` | tf.data pipeline, one training run, experiment log, manual GradientTape step |
| `src/evaluate.py` | metrics, EPA confusion matrix, failure categories, the test-table command |
| `src/predict.py` | inference on raw rows, used by the demo (picks the full or the light model) |
| `src/transfer.py` | light model (16 shared inputs) and the other-cities test |
| `notebooks/` | 5 notebooks, one per milestone; they import their functions from `src/` |
| `configs/` | `split.json` and one JSON file per experiment configuration |
| `data/` | download script and data README (the data itself is not in git) |
| `models/` | saved models, `preprocessor.joblib`, `inference_config.json` |
| `results/` | `experiments.csv` (the experiment log: one row per run and split), training histories, result tables, `figures/` with learning curves and plots. `experiments/README.md` points here. |
| `app/` | Streamlit app: `demo_app.py` (entry), `app_pages/dashboard.py` (test-period replay map, HTML in `dashboard/haze.html`), `app_pages/forecast.py` (one forecast from 24 rows), `app_pages/other_cities.py` (other-cities results), sample input window |
| `report/` | final report and slides |

### Notebooks

| Notebook | Milestone | What it does |
|---|---|---|
| `milestone1_EDA.ipynb` | 1 | exploratory analysis, findings turned into decisions |
| `milestone2_Cleaning_Splits.ipynb` | 2 | impossible values, gap filling, missing flags, time split, leakage checks |
| `milestone2_Features_Baselines.ipynb` | 2 | features, Yeo-Johnson scaling, 24 h windows, persistence and Ridge baselines |
| `milestone3_Sequence_Models.ipynb` | 3 | SimpleRNN, LSTM, GRU, parameter counts by hand, GradientTape step, SGD vs momentum vs Adam |
| `milestone4_Tuning_Final.ipynb` | 4 | one-factor tuning, ablations, 3 seeds, final test, EPA confusion matrix, failure cases, inference checks |

## Team

| Member | Role |
|---|---|
| | Tech Lead |
| | Data Engineer |
| | Baseline / EDA |
| | Model Architect |
| | Experimentation |
| | Evaluation / Deployment |

## Data licence and citation

Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473(2205). Data: UCI Machine Learning Repository, CC BY 4.0.

Liang, X. et al. (2016). PM2.5 data reliability, consistency, and air quality assessment in five Chinese cities. *Journal of Geophysical Research: Atmospheres*, 121(17). Data: UCI Machine Learning Repository, dataset 394, CC BY 4.0.
