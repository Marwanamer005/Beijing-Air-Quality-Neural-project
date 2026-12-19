"""Loading, cleaning, splitting and preprocessing of the Beijing multi-site data.

Every function here is used by the notebooks AND by src/predict.py, so training
and inference share one copy of the preprocessing.

Owners (from the notebooks): load_raw, time_split, check_no_leakage - Marwan (Tech Lead);
fix_impossible_values - Rodaina (Data Eng); fill_short_gaps - Baseline/EDA owner;
add_missing_flag, missing_report - Mohamed; validate_cleaning - Evaluation owner;
save_outputs - Experimentation owner; features, scalers and windows - Milestone 2/3 notebooks.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_PATH = ROOT / "data" / "interim" / "clean.csv"
SPLIT_PATH = ROOT / "configs" / "split.json"

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
TARGET = "PM2.5"
SKEWED = POLLUTANTS + ["WSPM"]                          # Yeo-Johnson (skew > 1 on train)
NORMAL = ["TEMP", "PRES", "DEWP", "RH", "wind_u", "wind_v"]   # StandardScaler

TRAIN_END = pd.Timestamp("2016-02-29 23:00")            # last hour of train (inclusive)
VAL_END = pd.Timestamp("2016-08-31 23:00")              # last hour of validation; test = after
LOOKBACK = 24                                           # hours of history in one window
HORIZON = 6                                             # forecast PM2.5 this many hours ahead

WIND_ANGLE = {d: i * 22.5 for i, d in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}

# Chinese New Year eve to the second day of the new year (fireworks)
CNY_DAYS = pd.to_datetime([
    "2014-01-30", "2014-01-31", "2014-02-01", "2014-02-02",
    "2015-02-18", "2015-02-19", "2015-02-20", "2015-02-21",
    "2016-02-07", "2016-02-08", "2016-02-09", "2016-02-10",
    "2017-01-27", "2017-01-28", "2017-01-29", "2017-01-30",
])


# ------------------------------------------------------------------ loading
def load_raw(raw_dir=RAW_DIR):
    """Read the 12 station CSVs and return one table sorted by station and time.

    Adds a `datetime` column built from year/month/day/hour and drops `No`
    (a row counter with no information).
    """
    files = sorted(Path(raw_dir).glob("PRSA_Data_*.csv"))
    if len(files) != 12:
        raise FileNotFoundError(f"Expected 12 station files in {raw_dir}, found {len(files)}. "
                                "Run: python data/download_data.py")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.drop(columns="No")
    return df.sort_values(["station", "datetime"]).reset_index(drop=True)


def load_clean(clean_path=CLEAN_PATH, split_path=SPLIT_PATH):
    """Read the clean table written by notebook 2 and the split dates.

    Returns (df, train_end, val_end).
    """
    df = pd.read_csv(clean_path, parse_dates=["datetime"])
    split = json.loads(Path(split_path).read_text())
    return df, pd.Timestamp(split["train_end"]), pd.Timestamp(split["val_end"])


# ------------------------------------------------------------------ cleaning
def fix_impossible_values(df, pm_tolerance=10):
    """Set physically impossible or capped sensor values to NaN.

    Rules: PM10 below PM2.5 by more than `pm_tolerance`, CO at the 10000 cap,
    PM10 at the 999 cap, O3 above 500. Returns (cleaned copy, count per rule).
    """
    df = df.copy()
    rules = {
        f"PM10 < PM2.5 - {pm_tolerance}": (df["PM10"] < df["PM2.5"] - pm_tolerance, "PM10"),
        "CO at cap (10000)": (df["CO"] >= 10000, "CO"),
        "PM10 at cap (999)": (df["PM10"] >= 999, "PM10"),
        "O3 above 500": (df["O3"] > 500, "O3"),
    }
    counts = {}
    for name, (mask, column) in rules.items():
        counts[name] = int(mask.sum())
        df.loc[mask, column] = np.nan
    return df, pd.Series(counts, name="values set to missing")


def short_gap_mask(series, max_len):
    """True for missing values that belong to a gap of at most `max_len` hours."""
    is_na = series.isna()
    run_id = (~is_na).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    return is_na & (run_len <= max_len)


def fill_short_gaps(df, pollutant_limit=3, weather_limit=24, wd_limit=3, pm_tolerance=10):
    """Fill short gaps per station: time interpolation for numbers, forward fill for wind direction.

    Pollutant gaps up to 3 h, weather up to 24 h, wind direction up to 3 h. Longer gaps stay
    missing. Interpolation can recreate PM10 < PM2.5 pairs, so the rule is applied again.
    """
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


def add_missing_flag(df_after, df_before):
    """Add `pm25_was_missing`: True where PM2.5 was missing in the raw data (filled or not)."""
    flag = df_before[["station", "datetime"]].assign(pm25_was_missing=df_before["PM2.5"].isna())
    return df_after.merge(flag, on=["station", "datetime"], how="left")


def missing_report(df_before, df_after, columns):
    """Missing values per column before and after cleaning, in % of rows."""
    return pd.DataFrame({
        "before %": df_before[columns].isna().mean() * 100,
        "after %": df_after[columns].isna().mean() * 100,
    }).round(2)


def validate_cleaning(df_clean, df_raw, pm_tolerance=10):
    """Assert the cleaning rules hold and that no observed PM2.5 value was changed."""
    assert len(df_clean) == len(df_raw), "cleaning must not add or drop rows"
    assert not df_clean.duplicated(["station", "datetime"]).any(), "duplicate station/hour"
    assert not (df_clean["PM10"] < df_clean["PM2.5"] - pm_tolerance).any(), "PM10 < PM2.5 still present"
    assert not (df_clean["CO"] >= 10000).any(), "CO cap still present"
    assert not (df_clean["O3"] > 500).any(), "O3 > 500 still present"
    raw_sorted = df_raw.sort_values(["station", "datetime"]).reset_index(drop=True)
    clean_sorted = df_clean.sort_values(["station", "datetime"]).reset_index(drop=True)
    observed = raw_sorted["PM2.5"].notna()
    assert (raw_sorted.loc[observed, "PM2.5"] == clean_sorted.loc[observed, "PM2.5"]).all(), \
        "an observed PM2.5 value was changed"
    return "All cleaning checks passed"


def clean(df_raw):
    """The whole notebook-2 cleaning in one call: impossible values, short gaps, missing flag."""
    fixed, _ = fix_impossible_values(df_raw)
    return add_missing_flag(fill_short_gaps(fixed), df_raw)


# ------------------------------------------------------------------ splitting
def time_split(df, train_end=TRAIN_END, val_end=VAL_END):
    """Split by time, never shuffled: train <= train_end < val <= val_end < test.

    Every station is cut at the same timestamps, so no period appears in two splits.
    """
    train = df[df["datetime"] <= train_end]
    val = df[(df["datetime"] > train_end) & (df["datetime"] <= val_end)]
    test = df[df["datetime"] > val_end]
    return train.copy(), val.copy(), test.copy()


def check_no_leakage(train, val, test):
    """Raise an AssertionError if the splits overlap in time or share a row.

    Returns a small summary table (rows and date range per split).
    """
    assert train["datetime"].max() < val["datetime"].min(), "train overlaps validation"
    assert val["datetime"].max() < test["datetime"].min(), "validation overlaps test"
    keys = [set(zip(s["station"], s["datetime"])) for s in (train, val, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "a row is in two splits"
    return pd.DataFrame({
        "rows": [len(s) for s in (train, val, test)],
        "from": [s["datetime"].min() for s in (train, val, test)],
        "to": [s["datetime"].max() for s in (train, val, test)],
    }, index=["train", "validation", "test"])


def save_outputs(df_clean, train_end, val_end, data_path=CLEAN_PATH, config_path=SPLIT_PATH):
    """Save the cleaned table and the split dates so every later notebook uses the same ones."""
    data_path, config_path = Path(data_path), Path(config_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(data_path, index=False)
    config_path.write_text(json.dumps({"train_end": str(train_end), "val_end": str(val_end)}, indent=2))
    return data_path, config_path


# ------------------------------------------------------------------ features and scaling
def encode_features(df, features=None):
    """Turn the clean table into the 34 numeric model inputs. Learns nothing from the data.

    `features`: the saved feature list (models/preprocessor.joblib). When given, the station
    one-hot always has all 12 columns, even if `df` holds one station (used by predict.py).
    """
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
    a, b = 17.625, 243.04   # Magnus formula for relative humidity (%)
    out["RH"] = (100 * np.exp(a * df["DEWP"] / (b + df["DEWP"])) / np.exp(a * df["TEMP"] / (b + df["TEMP"]))).clip(upper=100)
    out["cny"] = df["datetime"].dt.normalize().isin(CNY_DAYS).astype(float)

    if features is None:
        out = pd.concat([out, pd.get_dummies(df["station"], prefix="st", dtype=float)], axis=1)
    else:
        for col in features:
            if col.startswith("st_"):
                out[col] = (df["station"] == col[3:]).astype(float)
    out["pm25_was_missing"] = df["pm25_was_missing"].astype(float)
    return out


def feature_names(encoded):
    """The model input columns of an encoded table (everything except station and datetime)."""
    return [c for c in encoded.columns if c not in ("station", "datetime")]


def fit_scalers(train_encoded):
    """Fit every transformer on the TRAINING split only (no leakage)."""
    return {
        "skewed": PowerTransformer(method="yeo-johnson").fit(train_encoded[SKEWED]),
        "normal": StandardScaler().fit(train_encoded[NORMAL]),
        "target": PowerTransformer(method="yeo-johnson").fit(train_encoded[[TARGET]].to_numpy()),
    }


def apply_scalers(encoded_df, scalers):
    """Apply already-fitted transformers. Missing values stay missing."""
    out = encoded_df.copy()
    out[SKEWED] = scalers["skewed"].transform(encoded_df[SKEWED])
    out[NORMAL] = scalers["normal"].transform(encoded_df[NORMAL])
    return out


# ------------------------------------------------------------------ windows
def make_windows(scaled_split, raw_split, features, target_scaler,
                 lookback=LOOKBACK, horizon=HORIZON, y_dtype=None):
    """Find every valid window in one split. Returns a dict of arrays (no 3-D copy).

    A window is valid when its 24 input hours are complete, it stays inside one station
    and the target hour (+6 h) holds a real (not filled) PM2.5 value.
    """
    s = scaled_split.sort_values(["station", "datetime"]).reset_index(drop=True)
    r = raw_split.sort_values(["station", "datetime"]).reset_index(drop=True)
    values = s[features].to_numpy(dtype=np.float32)

    complete = ~np.isnan(values).any(axis=1)
    pos = s.groupby("station").cumcount().to_numpy()            # hour number inside its station
    n_station = s.groupby("station")["station"].transform("size").to_numpy()
    full_history = pd.Series(complete).groupby(s["station"]).transform(
        lambda x: x.rolling(lookback).sum()).to_numpy() == lookback

    target_raw = r.groupby("station")[TARGET].shift(-horizon).to_numpy()
    target_real = ~r.groupby("station")["pm25_was_missing"].shift(-horizon).fillna(True).astype(bool).to_numpy()

    ok = (pos >= lookback - 1) & (pos + horizon < n_station) & full_history \
        & ~np.isnan(target_raw) & target_real
    ends = np.flatnonzero(ok)
    y_scaled = target_scaler.transform(target_raw[ends].reshape(-1, 1)).ravel()
    return {
        "values": values,                                   # (hours, features), scaled
        "ends": ends,                                       # row of the last hour of each window
        "y": target_raw[ends],                              # PM2.5 at +6 h, ug/m3
        "y_scaled": y_scaled if y_dtype is None else y_scaled.astype(y_dtype),
        "pm25_now": r[TARGET].to_numpy()[ends],             # PM2.5 at the last hour, ug/m3
        "station": s["station"].to_numpy()[ends],
        "time": s["datetime"].to_numpy()[ends],
        "hours": len(s),
    }


def get_X(win, idx=None, lookback=LOOKBACK):
    """Build the 3-D input (windows, lookback, features) for the chosen windows only."""
    ends = win["ends"] if idx is None else win["ends"][idx]
    offsets = np.arange(-lookback + 1, 1)
    return win["values"][ends[:, None] + offsets]


def build_windows(prep, clean_path=CLEAN_PATH, split_path=SPLIT_PATH, y_dtype=np.float32):
    """Clean table + saved preprocessor -> windows for train, validation and test.

    `prep` is the dict saved in models/preprocessor.joblib (scalers, features, lookback, horizon).
    Returns (win, df_clean).
    """
    df_clean, train_end, val_end = load_clean(clean_path, split_path)
    encoded = encode_features(df_clean)
    assert feature_names(encoded) == prep["features"], "feature list changed since notebook 3"
    enc = time_split(encoded, train_end, val_end)
    raw = time_split(df_clean, train_end, val_end)
    win = {name: make_windows(apply_scalers(e, prep["scalers"]), r, prep["features"], prep["scalers"]["target"],
                              prep["lookback"], prep["horizon"], y_dtype=y_dtype)
           for name, e, r in zip(("train", "validation", "test"), enc, raw)}
    return win, df_clean
