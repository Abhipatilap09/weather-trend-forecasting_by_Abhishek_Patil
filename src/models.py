# src/models.py
from __future__ import annotations
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import tensorflow as tf
from keras import layers


def train_test_split_ts(series: pd.Series, test_days: int = 30):
    series = series.dropna().copy()
    if len(series) <= test_days + 10:
        raise ValueError("Not enough points for split. Reduce test_days or aggregate differently.")
    train = series.iloc[:-test_days]
    test = series.iloc[-test_days:]
    return train, test


def forecast_naive_last_value(train: pd.Series, horizon: int):
    last = float(train.iloc[-1])
    return np.full(horizon, last, dtype=float)


def fit_forecast_sarimax(train: pd.Series, horizon: int, order=(1,1,1), seasonal_order=(0,0,0,0)):
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    res = model.fit(disp=False)
    pred = res.forecast(steps=horizon)
    return np.asarray(pred, dtype=float), res


def make_lag_features(series: pd.Series, lags: int = 14) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df = df.dropna()
    return df


def fit_forecast_xgboost(series: pd.Series, horizon: int, lags: int = 14, seed: int = 42):
    feat = make_lag_features(series, lags=lags)
    X = feat.drop(columns=["y"]).values
    y = feat["y"].values

    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        objective="reg:squarederror"
    )
    model.fit(X, y)

    # recursive forecasting
    history = series.copy()
    preds = []
    for _ in range(horizon):
        window = history.iloc[-lags:].values
        x_next = window[::-1]  # last value becomes lag_1 etc
        # lag_1 = y(t-1) ... lag_lags = y(t-lags)
        # our window is last lags in chronological order, so reverse.
        x_next = x_next.reshape(1, -1)
        yhat = float(model.predict(x_next)[0])
        preds.append(yhat)
        history = pd.concat([history, pd.Series([yhat], index=[history.index[-1] + pd.Timedelta(days=1)])])
    return np.array(preds, dtype=float), model


def _make_lstm_dataset(values: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def fit_forecast_lstm(series: pd.Series, horizon: int, lookback: int = 30, epochs: int = 12, seed: int = 42):
    tf.random.set_seed(seed)
    np.random.seed(seed)

    s = series.dropna().astype(float).copy()
    values = s.values.reshape(-1, 1)

    scaler = StandardScaler()
    values_scaled = scaler.fit_transform(values).flatten()

    X, y = _make_lstm_dataset(values_scaled, lookback=lookback)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = tf.keras.Sequential([
        layers.Input(shape=(lookback, 1)),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)

    # recursive forecasting
    history = values_scaled.tolist()
    preds_scaled = []
    for _ in range(horizon):
        x = np.array(history[-lookback:]).reshape(1, lookback, 1)
        yhat = float(model.predict(x, verbose=0)[0][0])
        preds_scaled.append(yhat)
        history.append(yhat)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds.astype(float), model, scaler


def ensemble_forecast(predictions: dict[str, np.ndarray], method: str = 'mean') -> np.ndarray:
    """
    Create ensemble forecast from multiple model predictions.
    
    Args:
        predictions: Dict of model names to prediction arrays
        method: Ensemble method ('mean', 'median', 'weighted')
    
    Returns:
        Ensemble prediction array
    """
    pred_arrays = list(predictions.values())
    
    if method == 'mean':
        return np.mean(pred_arrays, axis=0)
    elif method == 'median':
        return np.median(pred_arrays, axis=0)
    elif method == 'weighted':
        # Simple equal weights for now
        weights = np.ones(len(pred_arrays)) / len(pred_arrays)
        return np.average(pred_arrays, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
