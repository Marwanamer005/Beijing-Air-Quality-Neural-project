"""PM2.5 forecast entry point (AIE231 Milestone 4, section 10).

Input : 24 consecutive hourly rows of ONE station, in the format of the original
        PRSA files (year, month, day, hour, PM2.5, PM10, SO2, NO2, CO, O3, TEMP,
        PRES, DEWP, RAIN, wd, WSPM, station). Missing values are allowed.
Output: PM2.5 in ug/m3 for 6 hours after the last input hour, its EPA band and an
        80 % interval.

Use it from Python:   from predict import predict;  predict("window.csv")
or from a terminal:   python src/predict.py --input window.csv

Cleaning and encoding are imported from src/data.py, the same functions the notebooks
train with (no copied preprocessing). The scalers are loaded from
models/preprocessor.joblib and never refitted. encode_features() gets the saved
feature list, so one station still gives all 12 station columns.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow's start-up messages

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CONFIG_FILE = "inference_config.json"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, so "src" imports work
from src.data import (POLLUTANTS, WEATHER, WIND_ANGLE,                       # noqa: E402
                      fix_impossible_values, fill_short_gaps, encode_features, apply_scalers)

NUMERIC_COLUMNS = POLLUTANTS + WEATHER
RAW_COLUMNS = ["year", "month", "day", "hour"] + NUMERIC_COLUMNS + ["wd", "station"]


class InputError(ValueError):
    """The raw input cannot be used. The message says what is wrong."""


# ---------------------------------------------------------------- loading
_CACHE = {}


def load_artifacts(models_dir=MODELS_DIR):
    """Read config, scalers and the network once. Later calls reuse them."""
    key = str(models_dir)
    if key not in _CACHE:
        models_dir = Path(models_dir)
        config = json.loads((models_dir / CONFIG_FILE).read_text())
        prep = joblib.load(models_dir / config["preprocessor_file"])
        _CACHE[key] = {"config": config, "scalers": prep["scalers"], "features": prep["features"],
                       "model": None, "models_dir": models_dir}
    return _CACHE[key]


def get_model(art):
    """Keras is imported only when a prediction is made, so the preprocessing can be tested without it."""
    if art["model"] is None:
        import keras
        art["model"] = keras.models.load_model(art["models_dir"] / art["config"]["model_file"], compile=False)
    return art["model"]


# ---------------------------------------------------------------- raw rows -> one (24, 34) input
def prepare_window(raw_rows, art):
    """Check, clean, encode and scale 24 raw rows. Returns (X, info). Raises InputError for bad input."""
    config, scalers, features = art["config"], art["scalers"], art["features"]
    lookback = config["lookback"]

    if isinstance(raw_rows, (str, Path)):
        raw_rows = pd.read_csv(raw_rows)                    # same reader as Milestone 2, so "NA" means missing
    if not isinstance(raw_rows, pd.DataFrame):
        raise InputError("input must be a CSV path or a pandas DataFrame")
    df = raw_rows.copy()

    absent = [c for c in RAW_COLUMNS if c not in df.columns]
    if absent:
        raise InputError(f"missing columns: {absent}")
    if len(df) != lookback:
        raise InputError(f"need exactly {lookback} hourly rows, got {len(df)}")

    stations = df["station"].dropna().unique()
    if len(stations) != 1:
        raise InputError(f"rows must come from exactly one station, found {list(stations)}")
    if stations[0] not in config["stations"]:
        raise InputError(f"unknown station '{stations[0]}', known: {config['stations']}")

    try:
        df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    except Exception as err:
        raise InputError(f"year/month/day/hour do not make valid timestamps: {err}")
    df = df.sort_values("datetime").reset_index(drop=True)
    steps = df["datetime"].diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise InputError("rows must be 24 consecutive hours, one row per hour, no gaps and no duplicates")

    for col in NUMERIC_COLUMNS:
        number = pd.to_numeric(df[col], errors="coerce")
        if (number.isna() & df[col].notna()).any():
            raise InputError(f"column {col} has a value that is not a number")
        df[col] = number.astype(float)
    df["wd"] = df["wd"].where(df["wd"].notna(), np.nan)
    wrong_wd = sorted(set(df["wd"].dropna()) - set(WIND_ANGLE))
    if wrong_wd:
        raise InputError(f"unknown wind direction {wrong_wd}, expected one of {list(WIND_ANGLE)}")

    # Milestone 2: flag from the RAW PM2.5, then impossible values, then short gaps
    flag = df["PM2.5"].isna()
    fixed, _ = fix_impossible_values(df)
    cleaned = fill_short_gaps(fixed)
    cleaned["pm25_was_missing"] = flag.to_numpy()
    cols = POLLUTANTS + WEATHER + ["wd"]
    n_filled = int(fixed[cols].isna().sum().sum() - cleaned[cols].isna().sum().sum())

    # Milestone 3: encode, then scale with the loaded scalers (never refitted)
    encoded = encode_features(cleaned, features)
    scaled = apply_scalers(encoded, scalers)
    X = scaled[features].to_numpy(dtype=np.float32)

    still_missing = scaled[features].isna()
    if still_missing.any().any():
        where = {c: int(still_missing[c].sum()) for c in features if still_missing[c].any()}
        raise InputError("values are still missing after cleaning (gaps too long or at the edge of the "
                         f"window); the model was never trained on such input. Missing per feature: {where}")

    info = {"station": str(stations[0]), "last_input_time": cleaned["datetime"].iloc[-1],
            "filled_values": n_filled}
    return X, info


# ---------------------------------------------------------------- the entry point
def to_band(values, edges):
    """EPA band index, same bins as the notebook: (0, 12], (12, 35.4], ... and > 250.4."""
    return np.searchsorted(np.asarray(edges[1:]), values, side="left")


def predict_many(inputs, models_dir=MODELS_DIR):
    """Forecast for a list of raw windows with ONE network call. Returns a list of dicts."""
    art = load_artifacts(models_dir)
    config = art["config"]
    prepared = [prepare_window(item, art) for item in inputs]
    X = np.stack([x for x, _ in prepared])
    scaled = get_model(art)(X, training=False).numpy()
    pm25 = np.clip(art["scalers"]["target"].inverse_transform(scaled.reshape(-1, 1)).ravel(), 0, None)

    results = []
    for value, (_, info) in zip(pm25, prepared):
        band = int(to_band(value, config["epa_band_edges"]))
        label = config["epa_band_labels"][band]
        q = config["interval"]["per_band"][label]
        results.append({
            "station": info["station"],
            "last_input_time": str(info["last_input_time"]),
            "target_time": str(info["last_input_time"] + pd.Timedelta(hours=config["horizon"])),
            "pm25_pred": round(float(value), 2),
            "epa_band": label,
            "interval_level": config["interval"]["level"],
            "interval_low": round(max(float(value + q["q_low"]), 0.0), 2),
            "interval_high": round(float(value + q["q_high"]), 2),
            "filled_values": info["filled_values"],
        })
    return results


def predict(raw_rows, models_dir=MODELS_DIR):
    """Forecast for ONE raw window (CSV path or DataFrame of 24 hourly rows)."""
    return predict_many([raw_rows], models_dir)[0]


def predict_auto(raw_rows, models_dir=MODELS_DIR):
    """Pick the model from the CSV's columns.

    All our PRSA columns and a known Beijing station -> the full model (34 inputs).
    Otherwise (e.g. the Five Cities format, or only PM2.5 + weather) -> the light model from
    src/transfer.py: 16 inputs, also trained only on our Beijing data. The result says which was used.
    """
    df = pd.read_csv(raw_rows) if isinstance(raw_rows, (str, Path)) else raw_rows
    art = load_artifacts(models_dir)
    lookback = art["config"]["lookback"]
    if all(c in df.columns for c in RAW_COLUMNS) and df["station"].dropna().isin(art["config"]["stations"]).all():
        result = predict(df.tail(lookback).reset_index(drop=True), models_dir)
        result["model"] = "full"
        return result
    from src.transfer import predict_light
    try:
        return predict_light(df, models_dir)
    except ValueError as err:
        raise InputError(str(err))


def main(argv=None):
    parser = argparse.ArgumentParser(description="PM2.5 forecast 6 hours ahead from 24 raw hourly rows of one station.")
    parser.add_argument("--input", required=True, help="CSV file with 24 consecutive hourly rows (PRSA format)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    try:
        result = predict(args.input)
    except (InputError, FileNotFoundError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Station {result['station']}: PM2.5 at {result['target_time']} = {result['pm25_pred']} ug/m3 "
              f"({result['epa_band']}), {int(result['interval_level'] * 100)} % interval "
              f"[{result['interval_low']}, {result['interval_high']}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
