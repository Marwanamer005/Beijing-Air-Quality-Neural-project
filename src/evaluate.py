"""Metrics, EPA confusion matrix, failure categories, and the one command that reproduces the test table.

    python -m src.evaluate                 # rebuilds the windows, scores every saved model on the test set
    python -m src.evaluate --predictions   # also writes results/test_predictions.csv for the dashboard

The test set is touched only here and in notebook 4, section 8, after the final model was chosen
on validation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, f1_score, confusion_matrix

from .data import ROOT, TARGET

EPA_BANDS = [0, 12, 35.4, 55.4, 150.4, 250.4, np.inf]
EPA_LABELS = ["Good", "Moderate", "Sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
HIGH = EPA_BANDS[4]            # "high-pollution hours": above 150.4 ug/m3
MODELS_DIR = ROOT / "models"


def to_band(values):
    """EPA band index 0-5 for PM2.5 values in ug/m3."""
    return pd.cut(values, EPA_BANDS, labels=False, include_lowest=True)


def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R2 in ug/m3, plus macro-F1 on the 6 EPA bands. Negative predictions are clipped to 0."""
    y_pred = np.clip(y_pred, 0, None)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "macro_F1_EPA": f1_score(to_band(y_true), to_band(y_pred), average="macro"),
    }


def predict_ugm3(model, X, target_scaler, batch_size=2048):
    """Predict the scaled target, then turn it back into ug/m3 with the training-set Yeo-Johnson."""
    scaled = model.predict(X, batch_size=batch_size, verbose=0)
    return target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()


def epa_confusion(y_true, y_pred, normalize=None):
    """6x6 confusion matrix of EPA bands (rows = actual band, columns = predicted band).

    normalize="true" gives the share of each actual band (rows sum to 1), i.e. recall on the diagonal.
    """
    cm = confusion_matrix(to_band(y_true), to_band(np.clip(y_pred, 0, None)), labels=range(6), normalize=normalize)
    return pd.DataFrame(cm, index=[f"actual {l}" for l in EPA_LABELS], columns=[f"pred {l}" for l in EPA_LABELS])


def per_band_report(y_true, y_pred):
    """Precision, recall and F1 per EPA band (the classification view of the regression)."""
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, n = precision_recall_fscore_support(to_band(y_true), to_band(np.clip(y_pred, 0, None)),
                                                 labels=range(6), zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "F1": f, "windows": n}, index=EPA_LABELS)


def failure_category(actual, predicted, now, big_change=100):
    """Name the failure type of each window (notebook 4, section 9).

    Missed rise: PM2.5 rose by >= 100 in 6 h and the forecast was too low.
    Missed drop: it fell by >= 100 and the forecast was too high.
    Persistent smog under-predicted: no big change, actual above 150.4, forecast too low.
    """
    change = np.asarray(actual) - np.asarray(now)
    rules = [
        (change >= big_change) & (predicted < actual),
        (-change >= big_change) & (predicted > actual),
        (np.abs(change) < big_change) & (actual > HIGH) & (predicted < actual),
    ]
    return np.select(rules, ["Missed rise", "Missed drop", "Persistent smog under-predicted"], default="Other")


def test_table(win, prep, models_dir=MODELS_DIR, seeds=(42, 43, 44)):
    """Score the baselines, the three Milestone 3 networks and the final model (3 seeds) on the test set."""
    import joblib
    import keras
    from .data import get_X
    from .models import lag_features, make_weighted_mse
    make_weighted_mse(1)                                  # registers the custom loss so the models load

    w, y = win["test"], win["test"]["y"]
    X = get_X(w)
    high = y > HIGH
    tscaler = prep["scalers"]["target"]

    def score(pred):
        pred = np.clip(pred, 0, None)
        return {**regression_metrics(y, pred), "MAE_high": mean_absolute_error(y[high], pred[high])}

    preds = {"Persistence": w["pm25_now"]}
    ridge = joblib.load(Path(models_dir) / "baseline_ridge.joblib")
    preds["Ridge (alpha=1000)"] = tscaler.inverse_transform(
        ridge.predict(lag_features(w, prep["features"])).reshape(-1, 1)).ravel()
    for name, rid in {"SimpleRNN": "SimpleRNN-adam-lr0.001-u64-s42", "LSTM": "LSTM-adam-lr0.001-u64-s42",
                      "GRU": "GRU-adam-lr0.001-u64-s42"}.items():
        preds[name] = predict_ugm3(keras.models.load_model(Path(models_dir) / f"{rid}.keras", compile=False), X, tscaler)
    rows = [{"model": n, **score(p)} for n, p in preds.items()]
    final = []
    for s in seeds:
        m = keras.models.load_model(Path(models_dir) / f"GRU-adam-lr0.001-u64-weighted_mse-s{s}.keras", compile=False)
        final.append({"model": f"Final (GRU, weighted MSE), seed {s}", **score(predict_ugm3(m, X, tscaler))})
    table = pd.DataFrame(rows + final).set_index("model")
    fin = pd.DataFrame(final).set_index("model")
    table.loc["Final, mean of 3 seeds"] = fin.mean()
    table.loc["Final, std of 3 seeds"] = fin.std()
    return table


def test_predictions(win, prep, models_dir=MODELS_DIR):
    """Every test window with its forecast, the 80 % interval and the actual value (feeds the dashboard).

    Uses the deployed model (final_model.keras, seed 44) and the interval from inference_config.json,
    exactly as predict.py does. One row per window: station, input_end, target_time, actual,
    pm25_now, final, gru_mse (the plain-MSE GRU, for comparison), low, high.
    """
    import json
    import keras
    from .data import get_X
    from .models import make_weighted_mse
    make_weighted_mse(1)
    cfg = json.loads((Path(models_dir) / "inference_config.json").read_text())
    w, X, ts = win["test"], get_X(win["test"]), prep["scalers"]["target"]
    final = np.clip(predict_ugm3(keras.models.load_model(Path(models_dir) / "final_model.keras", compile=False), X, ts), 0, None)
    gru = np.clip(predict_ugm3(keras.models.load_model(Path(models_dir) / "GRU-adam-lr0.001-u64-s42.keras",
                                                       compile=False), X, ts), 0, None)
    labels, per_band = cfg["epa_band_labels"], cfg["interval"]["per_band"]
    band = np.searchsorted(np.asarray(cfg["epa_band_edges"][1:]), final, side="left")
    q_low = np.array([per_band[l]["q_low"] for l in labels])[band]
    q_high = np.array([per_band[l]["q_high"] for l in labels])[band]
    t = pd.to_datetime(w["time"])
    return pd.DataFrame({"station": w["station"], "input_end": t, "target_time": t + pd.Timedelta(hours=prep["horizon"]),
                         "actual": w["y"], "pm25_now": w["pm25_now"], "final": final.round(1), "gru_mse": gru.round(1),
                         "low": np.maximum(final + q_low, 0).round(1), "high": (final + q_high).round(1)})


def main(argv=None):
    import joblib
    from .data import build_windows
    p = argparse.ArgumentParser(description="Reproduce the final test-set table from the saved models.")
    p.add_argument("--out", default=str(ROOT / "results" / "test_metrics_reproduced.csv"))
    p.add_argument("--predictions", action="store_true",
                   help="also write results/test_predictions.csv (every test forecast, used by the dashboard)")
    a = p.parse_args(argv)
    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    win, _ = build_windows(prep)
    if a.predictions:
        out = ROOT / "results" / "test_predictions.csv"
        test_predictions(win, prep).to_csv(out, index=False)
        print(f"saved {out}")
    table = test_table(win, prep)
    table.round(3).to_csv(a.out)
    with pd.option_context("display.width", 140, "display.max_columns", 10):
        print(table.round(3))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
