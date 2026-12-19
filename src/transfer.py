"""Bonus: does a model trained on our Beijing data work on a NEW dataset?

New dataset: UCI "PM2.5 Data of Five Chinese Cities" (id 394, CC BY 4.0), hourly 2010-2015 for
Beijing, Shanghai, Guangzhou, Chengdu and Shenyang. Put its 5 CSVs in data/raw/five_cities/.
It has PM2.5 and weather but no PM10/SO2/NO2/CO/O3, so the full 34-input model cannot read it.

Steps
    python -m src.transfer --train-light   # 1. "light" GRU on OUR Beijing data, only inputs both datasets share
    python -m src.transfer --evaluate      # 2. zero-shot on each city + persistence + a model retrained per city

1. Light model: same setup as the final model (GRU 64, dropout 0.2, weighted MSE, Adam 1e-3, seed 44,
   same train/validation/test dates) with 16 inputs: PM2.5, weather, wind, rain, hour/month, missing flag.
   Scalers are fitted on our Beijing training split. Saved as models/light_model.keras and
   models/light_preprocessor.joblib (scalers, feature list and an 80 % interval from validation errors).
2. For every city (US consulate monitor, "PM_US Post"), time-ordered 70 / 15 / 15 split. All scores are on
   the city's last 15 %:
     zero-shot   - the Beijing light model and Beijing scalers, unchanged (nothing learned from the city)
     persistence - PM2.5 in 6 h = PM2.5 now
     retrained   - the same light setup trained from scratch on the city's first 70 % (upper reference)
   Writes results/transfer_results.csv and results/figures/transfer_mae.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler

from .data import ROOT, TARGET, LOOKBACK, HORIZON, TRAIN_END, VAL_END, WIND_ANGLE, load_clean, \
    short_gap_mask, make_windows, get_X, time_split
from .evaluate import regression_metrics, predict_ugm3, HIGH, EPA_BANDS, EPA_LABELS

MODELS_DIR = ROOT / "models"
CITY_DIR = ROOT / "data" / "raw" / "five_cities"
OUT_CSV = ROOT / "results" / "transfer_results.csv"
OUT_FIG = ROOT / "results" / "figures" / "transfer_mae.png"
CITIES = ["Beijing", "Shanghai", "Guangzhou", "Chengdu", "Shenyang"]

LIGHT_SKEWED = ["PM2.5", "WSPM"]
LIGHT_NORMAL = ["TEMP", "PRES", "DEWP", "RH", "wind_u", "wind_v"]
LIGHT_FEATURES = LIGHT_SKEWED + LIGHT_NORMAL + ["hour_sin", "hour_cos", "month_sin", "month_cos",
                                                 "wd_sin", "wd_cos", "is_raining", "pm25_was_missing"]
QUADRANT = {"NE": 45.0, "SE": 135.0, "SW": 225.0, "NW": 315.0}     # Five Cities wind groups (cbwd)
FINAL = dict(units=64, dropout=0.2, lr=1e-3, batch_size=256, seed=44, max_epochs=30)


# ------------------------------------------------------------------ one common table for both datasets
def to_quadrant(angle_deg):
    """16-point direction (degrees) -> centre of its quadrant (45, 135, 225, 315), like the cbwd groups."""
    return (np.floor(np.asarray(angle_deg, dtype=float) % 360 / 90) * 90 + 45)


def light_encode(df):
    """Common table (station, datetime, PM2.5, TEMP, PRES, DEWP, WSPM, wd_angle, calm, RAIN,
    pm25_was_missing) -> the 16 light inputs. Learns nothing from the data."""
    out = df[["station", "datetime"]].copy()
    for col in ["PM2.5", "TEMP", "PRES", "DEWP", "WSPM"]:
        out[col] = df[col]
    hour, month = df["datetime"].dt.hour, df["datetime"].dt.month
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    angle = np.deg2rad(df["wd_angle"])
    still = df["calm"].astype(bool)
    out["wd_sin"] = np.where(still, 0.0, np.sin(angle))
    out["wd_cos"] = np.where(still, 0.0, np.cos(angle))
    out.loc[df["wd_angle"].isna(), ["wd_sin", "wd_cos"]] = np.nan
    out["wind_u"], out["wind_v"] = df["WSPM"] * out["wd_sin"], df["WSPM"] * out["wd_cos"]
    out["is_raining"] = (df["RAIN"] > 0).astype(float).where(df["RAIN"].notna())
    a, b = 17.625, 243.04
    out["RH"] = (100 * np.exp(a * df["DEWP"] / (b + df["DEWP"])) / np.exp(a * df["TEMP"] / (b + df["TEMP"]))).clip(upper=100)
    out["pm25_was_missing"] = df["pm25_was_missing"].astype(float)
    return out[["station", "datetime"] + LIGHT_FEATURES]


def beijing_common(df_clean):
    """Our cleaned Beijing table -> common table. Wind direction becomes its quadrant; < 0.5 m/s counts as calm."""
    out = df_clean[["station", "datetime", "PM2.5", "TEMP", "PRES", "DEWP", "WSPM", "RAIN", "pm25_was_missing"]].copy()
    out["wd_angle"] = to_quadrant(df_clean["wd"].map(WIND_ANGLE))
    out.loc[df_clean["wd"].isna(), "wd_angle"] = np.nan
    out["calm"] = df_clean["WSPM"] < 0.5
    return out


def load_city(city, city_dir=CITY_DIR):
    """One Five Cities CSV -> cleaned common table. PM2.5 from the US consulate monitor ("PM_US Post").

    Same short-gap rules as our data: PM2.5 gaps up to 3 h, weather up to 24 h, wind direction up to 3 h.
    Iws is a running sum of wind speed while the direction stays the same, so the hourly speed is its step.
    """
    path = next(Path(city_dir).glob(f"{city}PM*.csv"))
    raw = pd.read_csv(path)
    raw["datetime"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    raw = raw.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))
    pm = raw["PM_US Post"].where(raw["PM_US Post"] >= 0)
    first, last = pm.first_valid_index(), pm.last_valid_index()
    raw, pm = raw.loc[first:last], pm.loc[first:last]

    step = raw["Iws"].diff()
    same_dir = raw["cbwd"].eq(raw["cbwd"].shift())
    wspm = pd.Series(np.where(same_dir & (step >= 0), step, raw["Iws"]), index=raw.index)
    out = pd.DataFrame({"PM2.5": pm, "TEMP": raw["TEMP"], "PRES": raw["PRES"], "DEWP": raw["DEWP"],
                        "WSPM": wspm.clip(lower=0, upper=30), "RAIN": raw["precipitation"].where(raw["precipitation"].between(0, 200)),     # 999990 = no data
                        "cbwd": raw["cbwd"]}, index=raw.index)
    was_missing = out["PM2.5"].isna()
    for cols, limit in ((["PM2.5"], 3), (["TEMP", "PRES", "DEWP", "WSPM", "RAIN"], 24)):
        for c in cols:
            mask = short_gap_mask(out[c], limit)
            out.loc[mask, c] = out[c].interpolate(method="time", limit_area="inside")[mask]
    mask = short_gap_mask(out["cbwd"], 3)
    out.loc[mask, "cbwd"] = out["cbwd"].ffill()[mask]
    out["wd_angle"] = out["cbwd"].map(QUADRANT)
    out.loc[out["cbwd"].eq("cv"), "wd_angle"] = 0.0
    out["calm"] = out["cbwd"].eq("cv")
    out["pm25_was_missing"] = was_missing
    out = out.rename_axis("datetime").reset_index()
    out.insert(0, "station", city)
    return out.drop(columns="cbwd")


# ------------------------------------------------------------------ scalers and windows
def fit_light_scalers(enc_train):
    return {"skewed": PowerTransformer(method="yeo-johnson").fit(enc_train[LIGHT_SKEWED]),
            "normal": StandardScaler().fit(enc_train[LIGHT_NORMAL]),
            "target": PowerTransformer(method="yeo-johnson").fit(enc_train[[TARGET]].to_numpy())}


def apply_light_scalers(enc, scalers):
    out = enc.copy()
    out[LIGHT_SKEWED] = scalers["skewed"].transform(enc[LIGHT_SKEWED])
    out[LIGHT_NORMAL] = scalers["normal"].transform(enc[LIGHT_NORMAL])
    return out


def windows(enc, common, scalers):
    return make_windows(apply_light_scalers(enc, scalers), common, LIGHT_FEATURES, scalers["target"], y_dtype=np.float32)


def split_70_15_15(common):
    """Time-ordered split of one city by hours: first 70 % / next 15 % / last 15 %."""
    t = common["datetime"].sort_values().unique()
    a, b = t[int(len(t) * 0.70) - 1], t[int(len(t) * 0.85) - 1]
    return (common[common.datetime <= a], common[(common.datetime > a) & (common.datetime <= b)],
            common[common.datetime > b])


# ------------------------------------------------------------------ training
def train_light(win_tr, win_va, ts, verbose=2):
    import keras
    from .models import build_model, get_loss, make_optimizer
    from .train import make_dataset, fit_model
    keras.utils.set_random_seed(FINAL["seed"])
    model = build_model("GRU", len(LIGHT_FEATURES), units=FINAL["units"], dropout=FINAL["dropout"], seed=FINAL["seed"])
    model.compile(optimizer=make_optimizer("adam", FINAL["lr"]), loss=get_loss("weighted_mse"))
    data = make_dataset(win_tr, np.arange(len(win_tr["ends"])), FINAL["batch_size"], shuffle=True, seed=FINAL["seed"])
    hist, secs = fit_model(model, data, get_X(win_va), win_va["y_scaled"], FINAL["max_epochs"], verbose=verbose)
    return model, hist, secs


def band_interval(y, pred):
    """80 % interval per predicted EPA band from validation errors (same rule as inference_config.json)."""
    err = y - pred
    band = np.searchsorted(np.asarray(EPA_BANDS[1:-1]), pred, side="left")
    lo, hi = np.percentile(err, [10, 90])
    out = {"overall": {"q_low": float(lo), "q_high": float(hi)}, "per_band": {}}
    for i, label in enumerate(EPA_LABELS):
        e = err[band == i]
        q = np.percentile(e, [10, 90]) if len(e) >= 200 else (lo, hi)
        out["per_band"][label] = {"q_low": float(q[0]), "q_high": float(q[1])}
    return out


def score(y, pred):
    pred = np.clip(pred, 0, None)
    high = y > HIGH
    return {**regression_metrics(y, pred), "MAE_high": float(np.abs(y[high] - pred[high]).mean()) if high.any() else np.nan}


def cmd_train_light(verbose=2):
    import joblib
    df_clean, train_end, val_end = load_clean()
    common = beijing_common(df_clean)
    enc = light_encode(common)
    enc_tr, enc_va, enc_te = time_split(enc, train_end, val_end)
    com_tr, com_va, com_te = time_split(common, train_end, val_end)
    scalers = fit_light_scalers(enc_tr)
    w = {n: windows(e, c, scalers) for n, e, c in (("train", enc_tr, com_tr), ("validation", enc_va, com_va), ("test", enc_te, com_te))}
    model, hist, secs = train_light(w["train"], w["validation"], scalers["target"], verbose)
    model.save(MODELS_DIR / "light_model.keras")
    ts = scalers["target"]
    val_pred = np.clip(predict_ugm3(model, get_X(w["validation"]), ts), 0, None)
    prep = {"scalers": scalers, "features": LIGHT_FEATURES, "lookback": LOOKBACK, "horizon": HORIZON,
            "interval": {"level": 0.8, **band_interval(w["validation"]["y"], val_pred)},
            "trained_on": "Beijing multi-site (our data), train split up to 2016-02-29",
            "epochs": len(hist["loss"]), "train_time_s": round(secs, 1)}
    joblib.dump(prep, MODELS_DIR / "light_preprocessor.joblib")
    rows = [{"dataset": "Beijing multi-site (ours)", "split": s, "model": "Light GRU (16 inputs)",
             **score(w[s]["y"], predict_ugm3(model, get_X(w[s]), ts)), "windows": len(w[s]["ends"])}
            for s in ("validation", "test")]
    rows.append({"dataset": "Beijing multi-site (ours)", "split": "test", "model": "Persistence",
                 **score(w["test"]["y"], w["test"]["pm25_now"]), "windows": len(w["test"]["ends"])})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "light_model_beijing.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"{len(hist['loss'])} epochs, {secs / 60:.1f} min")


def cmd_evaluate(cities=CITIES, verbose=0):
    import joblib
    import keras
    from .models import make_weighted_mse
    make_weighted_mse(1)
    prep = joblib.load(MODELS_DIR / "light_preprocessor.joblib")
    bj_model = keras.models.load_model(MODELS_DIR / "light_model.keras", compile=False)
    rows = []
    for city in cities:
        common = load_city(city)
        tr, va, te = split_70_15_15(common)
        enc = {n: light_encode(c) for n, c in (("train", tr), ("validation", va), ("test", te))}
        info = {"dataset": f"Five Cities: {city}", "period": f"{common.datetime.min():%Y-%m} to {common.datetime.max():%Y-%m}",
                "test_from": f"{te.datetime.min():%Y-%m-%d}"}
        # zero-shot: Beijing scalers + Beijing model, nothing fitted on this city
        w0 = windows(enc["test"], te, prep["scalers"])
        y = w0["y"]
        rows.append({**info, "model": "Zero-shot (Beijing light model)",
                     **score(y, predict_ugm3(bj_model, get_X(w0), prep["scalers"]["target"])), "windows": len(y)})
        rows.append({**info, "model": "Persistence", **score(y, w0["pm25_now"]), "windows": len(y)})
        # retrained on this city (its own scalers and model): the upper reference
        sc = fit_light_scalers(enc["train"])
        wt, wv, wte = (windows(enc[n], c, sc) for n, c in (("train", tr), ("validation", va), ("test", te)))
        m, hist, secs = train_light(wt, wv, sc["target"], verbose)
        rows.append({**info, "model": "Retrained on this city", **score(wte["y"], predict_ugm3(m, get_X(wte), sc["target"])),
                     "windows": len(wte["y"]), "epochs": len(hist["loss"])})
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(pd.DataFrame(rows[-3:])[["dataset", "model", "MAE", "R2", "windows"]].round(3).to_string(index=False))
    plot_results(pd.DataFrame(rows))


def plot_results(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["Zero-shot (Beijing light model)", "Retrained on this city", "Persistence"]
    colors = {"Zero-shot (Beijing light model)": "#2f6db3", "Retrained on this city": "#8fb9e6", "Persistence": "#b0b0b0"}
    cities = df["dataset"].unique()
    x = np.arange(len(cities))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(order):
        vals = [df[(df.dataset == c) & (df.model == m)]["MAE"].mean() for c in cities]
        ax.bar(x + (i - 1) * 0.26, vals, 0.26, label=m, color=colors[m])
    ax.set_xticks(x, [c.replace("Five Cities: ", "") for c in cities])
    ax.set_ylabel("Test MAE (µg/m³)")
    ax.set_title("Beijing-trained light GRU on new cities (lower is better)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train-light", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--cities", nargs="*", default=CITIES)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    if a.train_light:
        cmd_train_light(verbose=0 if a.quiet else 2)
    if a.evaluate:
        cmd_evaluate(a.cities, verbose=0 if a.quiet else 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ------------------------------------------------------------------ inference on a new CSV (used by predict.py)
FIVE_CITIES_COLUMNS = ["year", "month", "day", "hour", "DEWP", "PRES", "TEMP", "cbwd", "Iws", "precipitation"]
GENERIC_COLUMNS = ["year", "month", "day", "hour", "PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd"]
_LIGHT = {}


def light_artifacts(models_dir=MODELS_DIR):
    if "prep" not in _LIGHT:
        import joblib
        import keras
        _LIGHT["prep"] = joblib.load(Path(models_dir) / "light_preprocessor.joblib")
        _LIGHT["model"] = keras.models.load_model(Path(models_dir) / "light_model.keras", compile=False)
    return _LIGHT["prep"], _LIGHT["model"]


def rows_to_common(df):
    """24 raw rows in Five Cities format (cbwd, Iws, PM_US Post) or a generic one
    (PM2.5, TEMP, PRES, DEWP, RAIN, WSPM, wd with 16 directions) -> common table + how many values were filled.
    Raises ValueError with a readable message."""
    df = df.copy()
    try:
        df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    except Exception as err:
        raise ValueError(f"year/month/day/hour do not make valid timestamps: {err}")
    df = df.sort_values("datetime").reset_index(drop=True)
    if not (df["datetime"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("rows must be consecutive hours, one row per hour")
    if all(c in df.columns for c in FIVE_CITIES_COLUMNS):
        pm_col = "PM_US Post" if "PM_US Post" in df.columns else "PM2.5" if "PM2.5" in df.columns else None
        if pm_col is None:
            raise ValueError("no PM2.5 column (expected 'PM_US Post' or 'PM2.5')")
        step = pd.to_numeric(df["Iws"], errors="coerce").diff()
        same = df["cbwd"].eq(df["cbwd"].shift())
        out = pd.DataFrame({"datetime": df["datetime"], "PM2.5": pd.to_numeric(df[pm_col], errors="coerce"),
                            "TEMP": df["TEMP"], "PRES": df["PRES"], "DEWP": df["DEWP"],
                            "WSPM": np.where(same & (step >= 0), step, df["Iws"]), "RAIN": df["precipitation"]})
        wd = df["cbwd"]
        unknown = sorted(set(wd.dropna()) - set(QUADRANT) - {"cv"})
        if unknown:
            raise ValueError(f"unknown cbwd values {unknown}, expected NE, SE, SW, NW or cv")
        angle, calm = wd.map(QUADRANT), wd.eq("cv")
        angle[calm] = 0.0
    elif all(c in df.columns for c in GENERIC_COLUMNS):
        out = df[["datetime", "PM2.5", "TEMP", "PRES", "DEWP", "WSPM", "RAIN"]].copy()
        unknown = sorted(set(df["wd"].dropna()) - set(WIND_ANGLE))
        if unknown:
            raise ValueError(f"unknown wind direction {unknown}")
        angle = pd.Series(to_quadrant(df["wd"].map(WIND_ANGLE)), index=df.index)
        angle[df["wd"].isna()] = np.nan
        calm = pd.to_numeric(df["WSPM"], errors="coerce") < 0.5
    else:
        raise ValueError("columns not recognised. Need either the Five Cities format "
                         f"{FIVE_CITIES_COLUMNS + ['PM_US Post']} or {GENERIC_COLUMNS}")
    for c in ["PM2.5", "TEMP", "PRES", "DEWP", "WSPM", "RAIN"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out.loc[out["PM2.5"] < 0, "PM2.5"] = np.nan
    out["wd_angle"], out["calm"] = angle.to_numpy(), calm.to_numpy()
    out["pm25_was_missing"] = out["PM2.5"].isna()
    before = int(out[["PM2.5", "TEMP", "PRES", "DEWP", "WSPM", "RAIN", "wd_angle"]].isna().sum().sum())
    g = out.set_index("datetime")
    for cols, limit in ((["PM2.5"], 3), (["TEMP", "PRES", "DEWP", "WSPM", "RAIN"], 24), (["wd_angle"], 3)):
        for c in cols:
            mask = short_gap_mask(g[c], limit)
            filler = g[c].ffill() if c == "wd_angle" else g[c].interpolate(method="time", limit_area="inside")
            g.loc[mask, c] = filler[mask]
    out = g.reset_index()
    after = int(out[["PM2.5", "TEMP", "PRES", "DEWP", "WSPM", "RAIN", "wd_angle"]].isna().sum().sum())
    out.insert(0, "station", str(df["station"].iloc[0]) if "station" in df.columns else "new data")
    return out, before - after


def predict_light(raw_rows, models_dir=MODELS_DIR):
    """Forecast 6 h ahead from the last 24 rows of a new CSV with the Beijing-trained light model."""
    prep, model = light_artifacts(models_dir)
    df = pd.read_csv(raw_rows) if isinstance(raw_rows, (str, Path)) else raw_rows
    lookback = prep["lookback"]
    if len(df) < lookback:
        raise ValueError(f"need at least {lookback} hourly rows, got {len(df)}")
    common, filled = rows_to_common(df.tail(lookback))
    X = apply_light_scalers(light_encode(common), prep["scalers"])[LIGHT_FEATURES]
    if X.isna().any().any():
        where = {c: int(X[c].isna().sum()) for c in LIGHT_FEATURES if X[c].isna().any()}
        raise ValueError(f"values still missing after filling short gaps: {where}")
    scaled = model(X.to_numpy(dtype=np.float32)[None], training=False).numpy()
    value = float(np.clip(prep["scalers"]["target"].inverse_transform(scaled.reshape(-1, 1)).ravel()[0], 0, None))
    band = int(np.searchsorted(np.asarray(EPA_BANDS[1:-1]), value, side="left"))
    q = prep["interval"]["per_band"][EPA_LABELS[band]]
    last = common["datetime"].iloc[-1]
    return {"station": common["station"].iloc[0], "last_input_time": str(last),
            "target_time": str(last + pd.Timedelta(hours=prep["horizon"])), "pm25_pred": round(value, 2),
            "epa_band": EPA_LABELS[band], "interval_level": prep["interval"]["level"],
            "interval_low": round(max(value + q["q_low"], 0.0), 2), "interval_high": round(value + q["q_high"], 2),
            "filled_values": filled, "model": "light"}
