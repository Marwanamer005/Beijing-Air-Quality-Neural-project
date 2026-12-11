"""PM2.5 forecast entry point (AIE231 Milestone 4, section 10).

Input : 24 consecutive hourly rows of ONE station, in the format of the original
        PRSA files (year, month, day, hour, PM2.5, PM10, SO2, NO2, CO, O3, TEMP,
        PRES, DEWP, RAIN, wd, WSPM, station). Missing values are allowed.
Output: PM2.5 in ug/m3 for 6 hours after the last input hour, its EPA band and an
        80 % interval.

Use it from Python:   from predict import predict;  predict("window.csv")
or from a terminal:   python src/predict.py --input window.csv

The cleaning and encoding functions are copies of Milestone 2 (cleaning) and
Milestone 3 (encode_features). The scalers are loaded from models/preprocessor.joblib
and never refitted. The only change: the station one-hot is built from the saved
feature list, so one station still gives all 12 columns.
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

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
SKEWED = POLLUTANTS + ["WSPM"]
NORMAL = ["TEMP", "PRES", "DEWP", "RH", "wind_u", "wind_v"]
NUMERIC_COLUMNS = POLLUTANTS + WEATHER
RAW_COLUMNS = ["year", "month", "day", "hour"] + NUMERIC_COLUMNS + ["wd", "station"]

WIND_ANGLE = {d: i * 22.5 for i, d in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}
CNY_DAYS = pd.to_datetime([
    "2014-01-30", "2014-01-31", "2014-02-01", "2014-02-02",
    "2015-02-18", "2015-02-19", "2015-02-20", "2015-02-21",
    "2016-02-07", "2016-02-08", "2016-02-09", "2016-02-10",
    "2017-01-27", "2017-01-28", "2017-01-29", "2017-01-30",
])


class InputError(ValueError):
    """The raw input cannot be used. The message says what is wrong."""


# ---------------------------------------------------------------- Milestone 2: cleaning (copied)
def fix_impossible_values(df, pm_tolerance=10):
    df = df.copy()
    rules = {
        "PM10 < PM2.5 - tolerance": (df["PM10"] < df["PM2.5"] - pm_tolerance, "PM10"),
        "CO at cap (10000)": (df["CO"] >= 10000, "CO"),
        "PM10 at cap (999)": (df["PM10"] >= 999, "PM10"),
        "O3 above 500": (df["O3"] > 500, "O3"),
    }
    for _, (mask, column) in rules.items():
        df.loc[mask, column] = np.nan
    return df


def short_gap_mask(series, max_len):
    is_na = series.isna()
    run_id = (~is_na).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    return is_na & (run_len <= max_len)


def fill_short_gaps(df, pollutant_limit=3, weather_limit=24, wd_limit=3, pm_tolerance=10):
    parts = []
    for _, g in df.groupby("station", sort=False):
        g = g.set_index("datetime")
        for columns, limit in ((POLLUTANTS, pollutant_limit), (WEATHER, weather_limit)):
            for col in columns:
                mask = short_gap_mask(g[col], limit)
                interpolated = g[col].interpolate(method="time", limit_area="inside")
                g.loc[mask, col] = interpolated[mask]
        mask = short_gap_mask(g["wd"], wd_limit)
        g.loc[mask, "wd"] = g["wd"].ffill()[mask]
        parts.append(g.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out.loc[out["PM10"] < out["PM2.5"] - pm_tolerance, "PM10"] = np.nan
    return out


# ---------------------------------------------------------------- Milestone 3: encoding (copied)
def encode_features(df, features):
    """Same features as Milestone 3. The station one-hot follows the saved feature list."""
    out = df[["station", "datetime"]].copy()
    for col in POLLUTANTS + ["TEMP", "PRES", "DEWP", "WSPM"]:
        out[col] = df[col]
    hour, month = df["datetime"].dt.hour, df["datetime"].dt.month
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    angle = np.deg2rad(df["wd"].map(WIND_ANGLE))
    out["wd_sin"], out["wd_cos"] = np.sin(angle), np.cos(angle)
    out["wind_u"], out["wind_v"] = df["WSPM"] * np.sin(angle), df["WSPM"] * np.cos(angle)
    out["is_raining"] = (df["RAIN"] > 0).astype(float).where(df["RAIN"].notna())
    a, b = 17.625, 243.04
    out["RH"] = (100 * np.exp(a * df["DEWP"] / (b + df["DEWP"])) / np.exp(a * df["TEMP"] / (b + df["TEMP"]))).clip(upper=100)
    out["cny"] = df["datetime"].dt.normalize().isin(CNY_DAYS).astype(float)
    for col in features:                                    # fixed one-hot: all 12 columns, always
        if col.startswith("st_"):
            out[col] = (df["station"] == col[3:]).astype(float)
    out["pm25_was_missing"] = df["pm25_was_missing"].astype(float)
    return out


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
    fixed = fix_impossible_values(df)
    cleaned = fill_short_gaps(fixed)
    cleaned["pm25_was_missing"] = flag.to_numpy()
    cols = POLLUTANTS + WEATHER + ["wd"]
    n_filled = int(fixed[cols].isna().sum().sum() - cleaned[cols].isna().sum().sum())

    # Milestone 3: encode, then scale with the loaded scalers (never refitted)
    encoded = encode_features(cleaned, features)
    scaled = encoded.copy()
    scaled[SKEWED] = scalers["skewed"].transform(encoded[SKEWED])
    scaled[NORMAL] = scalers["normal"].transform(encoded[NORMAL])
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
