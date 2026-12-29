"""LSTM next-step spread-change model utilities.

TensorFlow is imported inside functions so non-LSTM parts of the project can run
without initialising the deep-learning runtime.
"""
import numpy as np


def make_sequences(values, lookback=48):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i-lookback:i])
        y.append(values[i])
    return np.asarray(X)[..., None], np.asarray(y)


def build_lstm(input_shape, units=32, dropout=0.1, learning_rate=1e-3):
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.LSTM(units),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def chronological_split(X, y, train_fraction=0.8):
    split = int(len(X) * train_fraction)
    if split <= 0 or split >= len(X):
        raise ValueError("Insufficient observations for chronological split.")
    return X[:split], y[:split], X[split:], y[split:]
