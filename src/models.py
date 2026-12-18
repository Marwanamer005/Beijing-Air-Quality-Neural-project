"""Baselines and neural architectures.

Baselines (Milestone 2): persistence and Ridge regression on lag features.
Networks (Milestones 3-4): one recurrent layer (SimpleRNN, LSTM or GRU) -> Dropout -> Dense(1),
with the hand parameter counts and the losses compared in Milestone 4.
"""
import numpy as np
from sklearn.linear_model import Ridge

from .data import LOOKBACK, TARGET

UNITS = 64
DROPOUT = 0.2
CLIPNORM = 1.0


# ------------------------------------------------------------------ baselines
def persistence_baseline(w):
    """Predict that PM2.5 in 6 hours equals PM2.5 now."""
    return w["pm25_now"]


def lag_features(w, features, lookback=LOOKBACK):
    """Flat table for the linear model: PM2.5 at each past hour + all inputs at the last hour."""
    pm_col = features.index(TARGET)
    lags = np.stack([w["values"][w["ends"] - k, pm_col] for k in range(lookback)], axis=1)
    return np.hstack([lags, w["values"][w["ends"]]])


def linear_baseline(X_train, y_train_scaled, alpha):
    """Fit Ridge regression on the scaled (Yeo-Johnson) target."""
    return Ridge(alpha=alpha).fit(X_train, y_train_scaled)


def ridge_predict_ugm3(model, X, target_scaler):
    """Predict with the Ridge baseline, then turn the scaled prediction back into ug/m3."""
    return target_scaler.inverse_transform(model.predict(X).reshape(-1, 1)).ravel()


# ------------------------------------------------------------------ hand parameter counts
def hand_params(cell, n_features, units=UNITS):
    """Parameters of the recurrent layer, from the gate formulas.

    SimpleRNN: u(F + u + 1)            one tanh block
    LSTM:      4u(F + u + 1)           forget, input, candidate, output
    GRU:       3u(F + u + 2)           update, reset, candidate; Keras reset_after adds a 2nd bias
    """
    F, u = n_features, units
    if cell == "SimpleRNN":
        return u * (F + u + 1)
    if cell == "LSTM":
        return 4 * u * (F + u + 1)
    if cell == "GRU":
        return 3 * u * (F + u + 2)
    raise ValueError(f"unknown cell {cell}")


def dense_params(units=UNITS):
    """Dense(1) after the recurrent layer: one weight per unit + one bias."""
    return units + 1


# ------------------------------------------------------------------ networks (Keras imported lazily)
def build_model(cell, n_features, lookback=LOOKBACK, units=UNITS, dropout=DROPOUT, seed=42, batchnorm=False):
    """Input (lookback, features) -> one recurrent layer -> [BatchNorm] -> Dropout -> Dense(1) linear."""
    import keras
    from keras import layers
    cells = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}
    keras.utils.set_random_seed(seed)
    stack = [keras.Input(shape=(lookback, n_features)), cells[cell](units, name=cell.lower())]
    if batchnorm:
        stack.append(layers.BatchNormalization(name="batchnorm"))
    stack += [layers.Dropout(dropout, name="dropout"), layers.Dense(1, name="output")]
    return keras.Sequential(stack, name=cell)


def make_weighted_mse(k=1.0):
    """MSE where a window counts 1 + k * max(y_scaled, 0) times: high-PM2.5 hours weigh more.

    k = 1 is the final model's loss (registered as "m4>weighted_mse" so saved models load).
    """
    import keras
    import tensorflow as tf
    name = "weighted_mse" if k == 1 else f"weighted_mse_k{k:g}"

    @keras.saving.register_keras_serializable(package="m4", name=name)
    def loss_fn(y_true, y_pred):
        y_true = tf.reshape(y_true, tf.shape(y_pred))
        weight = 1.0 + k * tf.nn.relu(y_true)
        return tf.reduce_mean(weight * tf.square(y_true - y_pred), axis=-1)

    loss_fn.__name__ = name
    return loss_fn


def get_loss(name):
    """'mse', 'huber', 'weighted_mse' or 'weighted_mse_k<k>' -> a Keras loss."""
    import keras
    if name == "mse":
        return "mse"
    if name == "huber":
        return keras.losses.Huber(delta=1.0)
    if name == "weighted_mse":
        return make_weighted_mse(1)
    if name.startswith("weighted_mse_k"):
        return make_weighted_mse(float(name.split("_k")[1]))
    raise ValueError(f"unknown loss {name}")


def make_optimizer(name, lr, clipnorm=CLIPNORM):
    """'sgd', 'momentum' (SGD + 0.9) or 'adam', all with gradient clipping by norm."""
    import keras
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, clipnorm=clipnorm)
    if name == "momentum":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9, clipnorm=clipnorm)
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    raise ValueError(f"unknown optimizer {name}")
