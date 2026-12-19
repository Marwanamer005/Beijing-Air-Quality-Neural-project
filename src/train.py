"""Training: tf.data pipeline, one training run with early stopping, experiment log, GradientTape step.

Command line (retrains one configuration from scratch and logs it):

    python -m src.train --config configs/final_model.json   # the final model (GRU, weighted MSE, seed 44)
    python -m src.train --config configs/m3_gru.json        # any other configuration in configs/
    python -m src.train --cell LSTM --units 54 --seed 42    # or set the options by hand

Options given on the command line win over the values in the config file.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, LOOKBACK, HORIZON, build_windows, get_X
from .models import UNITS, DROPOUT, build_model, get_loss, make_optimizer
from .evaluate import regression_metrics, predict_ugm3

MODELS_DIR = ROOT / "models"
RESULTS_PATH = ROOT / "results" / "experiments.csv"
HIST_PATH = ROOT / "results" / "histories_m4.json"
BATCH_SIZE = 256
MAX_EPOCHS = 30
PATIENCE = 5
TRAIN_EVAL_N = 50_000


def make_dataset(w, idx, batch_size, shuffle, seed=42, lookback=LOOKBACK):
    """tf.data pipeline: window ids -> (shuffled) batches of (X, y) built on the fly with tf.gather.

    Avoids building the 1.3 GB 3-D training array in memory.
    """
    import tensorflow as tf
    values = tf.constant(w["values"])
    ends = tf.constant(w["ends"][idx], dtype=tf.int32)
    y = tf.constant(w["y_scaled"][idx])
    offsets = tf.range(-lookback + 1, 1)
    ds = tf.data.Dataset.range(len(idx))
    if shuffle:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)

    def to_xy(i):
        i = tf.cast(i, tf.int32)
        rows = tf.gather(ends, i)[:, None] + offsets          # (batch, 24) row numbers
        return tf.gather(values, rows), tf.gather(y, i)       # X (batch, 24, 34), y (batch,)

    return ds.batch(batch_size).map(to_xy, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def make_run_id(cell, optimizer, lr, units, batch_size=BATCH_SIZE, dropout=DROPOUT, seed=42,
                loss="mse", batchnorm=False):
    """Unique name of a run, e.g. GRU-adam-lr0.001-u64-weighted_mse-s44. Defaults are left out."""
    run_id = f"{cell}-{optimizer}-lr{lr:g}-u{units}"
    if batch_size != BATCH_SIZE:
        run_id += f"-b{batch_size}"
    if dropout != DROPOUT:
        run_id += f"-d{dropout:g}"
    if loss != "mse":
        run_id += f"-{loss}"
    if batchnorm:
        run_id += "-bn"
    return run_id + f"-s{seed}"


def log_run(rows, notebook, lookback, horizon, path=RESULTS_PATH):
    """Append one run (one row per split) to the shared experiment log; the same run_id replaces old rows."""
    path = Path(path)
    new = pd.DataFrame(rows).assign(notebook=notebook, lookback=lookback, horizon=horizon)
    if path.exists():
        old = pd.read_csv(path)
        if "run_id" in old.columns:
            old = old[~old["run_id"].isin(new["run_id"])]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def log_results(rows, notebook, lookback, horizon, path=RESULTS_PATH):
    """Baseline version of the log (Milestone 2): rows keyed by model name, re-runs replace old rows."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    new = pd.DataFrame(rows).assign(notebook=notebook, lookback=lookback, horizon=horizon,
                                    logged_at=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["notebook"] == notebook) & old["model"].isin(new["model"])
                   & old.get("run_id", pd.Series(np.nan, index=old.index)).isna())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def is_logged(run_id, path=RESULTS_PATH):
    """True if the run already has rows in the experiment log (used to skip finished runs)."""
    path = Path(path)
    return path.exists() and pd.read_csv(path)["run_id"].eq(run_id).any()


def fit_model(model, train_ds, X_val, y_val_scaled, max_epochs=MAX_EPOCHS, patience=PATIENCE, verbose=2):
    """Train with early stopping on validation loss (best weights restored). Returns (history, seconds)."""
    import keras
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    start = time.time()
    hist = model.fit(train_ds, validation_data=(X_val, y_val_scaled), epochs=max_epochs,
                     callbacks=[stop], shuffle=False, verbose=verbose)    # tf.data already shuffles
    return hist.history, time.time() - start


def save_history(run_id, history, path=HIST_PATH):
    """Keep every run's loss curve in one JSON file, so plots work without retraining."""
    path = Path(path)
    all_h = json.loads(path.read_text()) if path.exists() else {}
    all_h[run_id] = {k: [float(v) for v in vals] for k, vals in history.items()}
    path.write_text(json.dumps(all_h))


def manual_step(model, X, y, lr=0.05):
    """One plain gradient-descent step with GradientTape. Returns (loss before, loss after, gradients)."""
    import keras
    import tensorflow as tf
    loss_fn = keras.losses.MeanSquaredError()
    y = np.asarray(y).reshape(-1, 1)
    before = float(loss_fn(y, model(X, training=False)))
    with tf.GradientTape() as tape:
        pred = model(X, training=True)                     # 1. forward (Dropout active)
        loss = loss_fn(y, pred)                            # 2. loss
    grads = tape.gradient(loss, model.trainable_variables)  # 3. gradients
    for w, g in zip(model.trainable_variables, grads):      # 4. update
        w.assign_sub(lr * g)
    after = float(loss_fn(y, model(X, training=False)))
    return before, after, grads


def train_run(win, target_scaler, train_idx, train_eval_idx, cell="GRU", optimizer="adam", lr=1e-3,
              units=UNITS, dropout=DROPOUT, batch_size=BATCH_SIZE, seed=42, loss="mse", batchnorm=False,
              max_epochs=MAX_EPOCHS, author="", notebook="src.train", extra=None,
              X_val=None, X_train_eval=None, models_dir=MODELS_DIR, log_path=RESULTS_PATH):
    """Build, train, score on train/validation, save the model and log one run.

    Returns (history, rows). `extra` adds columns to the log rows (study, factor, variant).
    """
    lookback = LOOKBACK
    n_features = win["train"]["values"].shape[1]
    X_val = get_X(win["validation"]) if X_val is None else X_val
    X_train_eval = get_X(win["train"], train_eval_idx) if X_train_eval is None else X_train_eval
    run_id = make_run_id(cell, optimizer, lr, units, batch_size, dropout, seed, loss, batchnorm)

    model = build_model(cell, n_features, lookback, units, dropout, seed, batchnorm)
    model.compile(optimizer=make_optimizer(optimizer, lr), loss=get_loss(loss))
    data = make_dataset(win["train"], train_idx, batch_size, shuffle=True, seed=seed)
    history, seconds = fit_model(model, data, X_val, win["validation"]["y_scaled"], max_epochs)
    model.save(Path(models_dir) / f"{run_id}.keras")
    save_history(run_id, history)

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    common = {"run_id": run_id, "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "author": author,
              "model": cell, "optimizer": optimizer, "lr": lr, "units": units, "dropout": dropout,
              "batch_size": batch_size, "train_fraction": len(train_idx) / len(win["train"]["ends"]),
              "seed": seed, "epochs_run": len(history["loss"]), "best_epoch": best_epoch,
              "train_time_s": round(seconds, 1), "params": model.count_params(), "loss": loss, **(extra or {})}
    rows = [
        {**common, "split": "train", **regression_metrics(
            win["train"]["y"][train_eval_idx], predict_ugm3(model, X_train_eval, target_scaler))},
        {**common, "split": "validation", **regression_metrics(
            win["validation"]["y"], predict_ugm3(model, X_val, target_scaler))},
    ]
    log_run(rows, notebook, LOOKBACK, HORIZON, log_path)
    print(f"{run_id}: {common['epochs_run']} epochs, best {best_epoch}, {seconds / 60:.1f} min, "
          f"val MAE {rows[1]['MAE']:.2f}")
    return history, rows


def main(argv=None):
    import joblib
    p = argparse.ArgumentParser(description="Train one configuration from scratch and add it to the experiment log.")
    p.add_argument("--config", help="JSON file in configs/ with any of the options below")
    p.add_argument("--cell", default="GRU", choices=["SimpleRNN", "LSTM", "GRU"])
    p.add_argument("--optimizer", default="adam", choices=["sgd", "momentum", "adam"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--units", type=int, default=UNITS)
    p.add_argument("--dropout", type=float, default=DROPOUT)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--loss", default="weighted_mse")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--batchnorm", action="store_true")
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--author", default=os.environ.get("USERNAME", ""))
    first, _ = p.parse_known_args(argv)
    if first.config:
        with open(first.config) as f:
            cfg = json.load(f)
        known = {act.dest for act in p._actions}
        p.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items() if k.replace("-", "_") in known})
    a = p.parse_args(argv)

    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    win, _ = build_windows(prep)
    rng = np.random.default_rng(42)                       # same subsets as the notebooks
    n = len(win["train"]["ends"])
    train_idx = np.sort(rng.choice(n, n, replace=False))
    train_eval_idx = rng.choice(train_idx, min(TRAIN_EVAL_N, n), replace=False)
    train_run(win, prep["scalers"]["target"], train_idx, train_eval_idx, a.cell, a.optimizer, a.lr, a.units,
              a.dropout, a.batch_size, a.seed, a.loss, batchnorm=a.batchnorm, max_epochs=a.max_epochs,
              author=a.author)


if __name__ == "__main__":
    main()
