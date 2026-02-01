# ============================================================
# Includes:
# 1) Load + Preprocess (minute-level)
# 2) Build daily series
# 3) ARIMA / LSTM / HYBRID forecasting
# 4) Residual-based anomaly detection (MAD) for all three
# ============================================================

import os
import random
import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# =========================
# CONFIG
# =========================
@dataclass
class Config:
    csv_path: str = "HomeC.csv"
    energy_col: str = "House overall"

    use_daily_kwh: bool = False

    baseline_train_ratio: float = 0.70

    hyb_train_frac: float = 0.70
    hyb_val_frac: float = 0.15

    arima_order_baseline: Tuple[int, int, int] = (2, 1, 1)
    arima_grid: Tuple[Tuple[int, int, int], ...] = ((1, 1, 1), (2, 1, 1), (2, 1, 2), (3, 1, 1))

    lstm_steps_baseline: int = 10
    lstm_units: int = 64
    lstm_epochs: int = 40
    lstm_batch: int = 32

    resid_steps_grid: Tuple[int, ...] = (7, 10, 14, 30)
    early_patience: int = 6

    mad_thresholds: Tuple[float, ...] = (3.5, 2.5, 2.0, 1.5)

    show_plots: bool = True


# =========================
# 0) REPRODUCIBILITY
# =========================
def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =========================
# 1) LOAD + PREPROCESS
# =========================
def load_homec(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[:-1]

    df["time"] = pd.to_datetime(df["time"], unit="s")
    df["time"] = pd.date_range("2016-01-01 05:00", periods=len(df), freq="min")
    df = df.set_index("time")
    return df


def preprocess_homec(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df.columns = [c.replace(" [kW]", "") for c in df.columns]

    if {"Furnace 1", "Furnace 2"}.issubset(df.columns):
        df["Furnace"] = df[["Furnace 1", "Furnace 2"]].sum(axis=1)

    kitchen_parts = [c for c in ("Kitchen 12", "Kitchen 14", "Kitchen 38") if c in df.columns]
    if len(kitchen_parts) > 0:
        df["Kitchen"] = df[kitchen_parts].sum(axis=1)

    drop_cols = [c for c in ("Furnace 1", "Furnace 2", "Kitchen 12", "Kitchen 14", "Kitchen 38", "icon", "summary")
                 if c in df.columns]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    if "cloudCover" in df.columns:
        df["cloudCover"] = pd.to_numeric(df["cloudCover"], errors="coerce")
        df["cloudCover"] = df["cloudCover"].bfill().ffill()

    return df


def build_daily_series(df: pd.DataFrame, col: str, use_daily_kwh: bool = False) -> pd.Series:
    s = df[col].copy()
    if not use_daily_kwh:
        return s.resample("D").mean().dropna()
    return (s.resample("D").sum() * (1 / 60)).dropna()


# =========================
# 2) COMMON HELPERS
# =========================
def print_line(title: str) -> None:
    print("\n" + "=" * len(title))
    print(title)
    print("=" * len(title))


def forecast_metrics(y_true: pd.Series, y_pred: pd.Series) -> Tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    return mae, rmse, mse


def make_sequences(arr_1d: np.ndarray, n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(arr_1d) - n_steps):
        X.append(arr_1d[i:i + n_steps])
        y.append(arr_1d[i + n_steps])
    return np.array(X), np.array(y)


def recursive_forecast(model: tf.keras.Model, last_window_scaled: np.ndarray, horizon: int, n_steps: int) -> np.ndarray:
    window = last_window_scaled.copy()
    preds = []
    for _ in range(horizon):
        x_in = window.reshape(1, n_steps, 1)
        next_val = model.predict(x_in, verbose=0)[0, 0]
        preds.append(next_val)
        window = np.append(window[1:], next_val)
    return np.array(preds)


def plot_train_test_forecast(train: pd.Series, test: pd.Series, forecast: pd.Series, title: str, ylabel: str) -> None:
    plt.figure(figsize=(15, 4))
    plt.plot(train, label="Train")
    plt.plot(test, label="Test")
    plt.plot(forecast, label="Forecast", linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# =========================
# 3) ARIMA
# =========================
def adf_stationarity_test(series_daily: pd.Series) -> None:
    x = series_daily.dropna().astype(float)
    n = len(x)

    if n < 20:
        print(f"[ADF] Skipped: sample size too short (n={n}).")
        return

    maxlag = max(0, min(10, (n // 2) - 2))

    try:
        if maxlag == 0:
            res = adfuller(x, maxlag=0, regression="c", autolag=None)
        else:
            res = adfuller(x, maxlag=maxlag, regression="c", autolag="AIC")
        print("ADF Statistic:", res[0])
        print("p-value:", res[1])
        print("Used maxlag:", maxlag)
    except ValueError as e:
        try:
            res = adfuller(x, maxlag=0, regression="c", autolag=None)
            print("ADF Statistic:", res[0])
            print("p-value:", res[1])
            print("Used maxlag: 0 (fallback)")
        except Exception as e2:
            print(f"[ADF] Failed: {e2} (original: {e})")

def arima_forecast(series_daily: pd.Series, order: Tuple[int, int, int], train_ratio: float) -> Tuple[pd.Series, pd.Series, pd.Series]:
    train_size = int(len(series_daily) * train_ratio)
    train = series_daily.iloc[:train_size]
    test = series_daily.iloc[train_size:]

    fit = ARIMA(train, order=order).fit()
    fc = fit.forecast(steps=len(test))
    fc.index = test.index
    return train, test, fc


# =========================
# 4) LSTM
# =========================
def build_lstm_model(n_steps: int, units: int) -> tf.keras.Model:
    model = Sequential([
        LSTM(units, activation="relu", input_shape=(n_steps, 1)),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def lstm_forecast_recursive(series_daily: pd.Series, n_steps: int, units: int, epochs: int, batch_size: int,
                           train_ratio: float) -> Tuple[pd.Series, pd.Series, pd.Series]:
    series_daily = series_daily.dropna()
    train_size = int(len(series_daily) * train_ratio)
    train = series_daily.iloc[:train_size]
    test = series_daily.iloc[train_size:]

    # protect against short train
    if len(train) <= (n_steps + 2):
        n_steps = max(2, len(train) // 3)
        print(f"[LSTM] Train too short → auto n_steps={n_steps}")

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1)).flatten()

    Xtr, ytr = make_sequences(train_scaled, n_steps)
    if Xtr.size == 0:
        raise ValueError(f"[LSTM] Not enough train samples for n_steps={n_steps}")

    Xtr = Xtr.reshape((Xtr.shape[0], Xtr.shape[1], 1))

    model = build_lstm_model(n_steps, units)
    early = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(Xtr, ytr, epochs=epochs, batch_size=batch_size, verbose=0, callbacks=[early])

    # recursive multi-step prediction
    last_window = train_scaled[-n_steps:]
    test_pred_scaled = recursive_forecast(model, last_window, len(test), n_steps)
    test_pred = scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).flatten()
    test_pred = pd.Series(test_pred, index=test.index, name="LSTM Forecast")

    return train, test, test_pred


def lstm_train_forecast_on_split(train_series: pd.Series, test_index: pd.Index,
                                 n_steps: int, units: int, epochs: int, batch_size: int) -> pd.Series:
    train_series = train_series.dropna()

    if len(train_series) <= (n_steps + 2):
        n_steps = max(2, len(train_series) // 3)
        print(f"[LSTM-SPLIT] Train too short → auto n_steps={n_steps}")

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_series.values.reshape(-1, 1)).flatten()

    Xtr, ytr = make_sequences(train_scaled, n_steps)
    if Xtr.size == 0:
        raise ValueError(f"[LSTM-SPLIT] Not enough train samples for n_steps={n_steps}")

    Xtr = Xtr.reshape((Xtr.shape[0], Xtr.shape[1], 1))

    model = build_lstm_model(n_steps, units)
    early = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(Xtr, ytr, epochs=epochs, batch_size=batch_size, verbose=0, callbacks=[early])

    last_window = train_scaled[-n_steps:]
    horizon = len(test_index)
    test_pred_scaled = recursive_forecast(model, last_window, horizon, n_steps)
    test_pred = scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).flatten()
    return pd.Series(test_pred, index=test_index, name="LSTM Forecast (Train+Val→Test)")

# =========================
# 5) HYBRID
# =========================
def split_train_val_test(series: pd.Series, train_frac: float, val_frac: float) -> Tuple[pd.Series, pd.Series, pd.Series]:
    n = len(series)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train = series.iloc[:train_end]
    val = series.iloc[train_end:val_end]
    test = series.iloc[val_end:]
    return train, val, test



def select_best_arima(train: pd.Series, val: pd.Series, arima_grid: List[Tuple[int, int, int]]) -> Tuple[Tuple[int, int, int], float]:
    best_order = None
    best_rmse = float("inf")

    for order in arima_grid:
        try:
            fit = ARIMA(train, order=order).fit()
            val_fc = fit.forecast(steps=len(val))
            val_fc.index = val.index
            _, rmse, _ = forecast_metrics(val, val_fc)
            print(f"order={order} | val RMSE={rmse:.4f}")
            if rmse < best_rmse:
                best_rmse = rmse
                best_order = order
        except Exception as e:
            print(f"order={order} | failed: {e}")

    if best_order is None:
        raise RuntimeError("All ARIMA orders failed in grid.")
    return best_order, float(best_rmse)

def build_resid_lstm(n_steps: int) -> tf.keras.Model:
    m = Sequential([
        LSTM(64, activation="relu", input_shape=(n_steps, 1)),
        Dense(1)
    ])
    m.compile(optimizer="adam", loss="mse")
    return m


def tune_residual_lstm_steps(train_resid: pd.Series, arima_val_fc: pd.Series, val: pd.Series,
                            steps_grid: List[int], patience: int) -> Tuple[int, float]:
    scaler = MinMaxScaler()
    resid_scaled = scaler.fit_transform(train_resid.values.reshape(-1, 1)).flatten()

    best_steps = None
    best_rmse = float("inf")

    for steps in steps_grid:
        if len(resid_scaled) <= steps + 5:
            continue

        Xr, yr = make_sequences(resid_scaled, steps)
        Xr = Xr.reshape((Xr.shape[0], Xr.shape[1], 1))

        m = build_resid_lstm(steps)
        early = EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)
        m.fit(Xr, yr, epochs=80, batch_size=32, verbose=0, callbacks=[early])

        last_r = resid_scaled[-steps:]
        val_r_pred_scaled = recursive_forecast(m, last_r, len(val), steps)
        val_r_pred = scaler.inverse_transform(val_r_pred_scaled.reshape(-1, 1)).flatten()
        val_r_pred = pd.Series(val_r_pred, index=val.index)

        hyb_val_fc = arima_val_fc + val_r_pred
        _, rmse, _ = forecast_metrics(val, hyb_val_fc)
        print(f"resid_n_steps={steps} | val RMSE={rmse:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_steps = steps

    if best_steps is None:
        raise RuntimeError("Residual LSTM tuning failed.")
    return int(best_steps), float(best_rmse)


def fit_hybrid_forecast(train: pd.Series, val: pd.Series, test: pd.Series,
                        best_arima: Tuple[int, int, int], best_steps: int, patience: int) -> Tuple[pd.Series, pd.Series]:
    """
    Returns:
      hyb_fc: hybrid forecast for TEST
      resid_tv: ARIMA in-sample residuals on TRAIN+VAL
    """
    trainval = pd.concat([train, val])

    arima_tv_fit = ARIMA(trainval, order=best_arima).fit()
    arima_test_fc = arima_tv_fit.forecast(steps=len(test))
    arima_test_fc.index = test.index

    resid_tv = (trainval - arima_tv_fit.fittedvalues).dropna()

    scaler = MinMaxScaler()
    resid_scaled = scaler.fit_transform(resid_tv.values.reshape(-1, 1)).flatten()

    if len(resid_scaled) <= best_steps + 5:
        best_steps = max(2, len(resid_scaled) // 3)
        print(f"[HYBRID] Residual series short → auto best_steps={best_steps}")

    Xr, yr = make_sequences(resid_scaled, best_steps)
    Xr = Xr.reshape((Xr.shape[0], Xr.shape[1], 1))

    m = build_resid_lstm(best_steps)
    early = EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)
    m.fit(Xr, yr, epochs=120, batch_size=32, verbose=0, callbacks=[early])

    last_r = resid_scaled[-best_steps:]
    test_r_pred_scaled = recursive_forecast(m, last_r, len(test), best_steps)
    test_r_pred = scaler.inverse_transform(test_r_pred_scaled.reshape(-1, 1)).flatten()
    test_r_pred = pd.Series(test_r_pred, index=test.index, name="Pred Residual")

    hyb_fc = arima_test_fc + test_r_pred
    return hyb_fc, resid_tv


def plot_hybrid(train: pd.Series, val: pd.Series, test: pd.Series, hyb_fc: pd.Series, ylabel: str) -> None:
    plt.figure(figsize=(16, 5))
    plt.plot(train, label="Train", alpha=0.7)
    plt.plot(val, label="Val", alpha=0.7)
    plt.plot(test, label="Test", alpha=0.8)
    plt.plot(hyb_fc, label="Hybrid Forecast (Test)", linewidth=2)
    plt.title("Hybrid (ARIMA + LSTM-on-residuals): Daily Forecast (Test)")
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



# =========================
# 6) ANOMALY (MAD)
# =========================
def robust_zscore_mad(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or np.isnan(mad):
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def detect_anomalies_mad(residuals: pd.Series, thresholds: Tuple[float, ...]) -> Tuple[pd.Index, float]:
    r = residuals.dropna()
    z = robust_zscore_mad(r.values)

    last_thr = thresholds[-1]
    for thr in thresholds:
        idx = r.index[np.abs(z) > thr]
        if len(idx) > 0:
            return idx, float(thr)
        last_thr = thr
    return pd.Index([]), float(last_thr)


def plot_anomalies_generic(test: pd.Series, forecast: pd.Series, anomalies_idx: pd.Index,
                           ylabel: str, title: str) -> None:
    plt.figure(figsize=(16, 5))
    plt.plot(test.index, test.values, label="Test Actual", alpha=0.75)
    plt.plot(forecast.index, forecast.values, label="Forecast", alpha=0.85)
    if len(anomalies_idx) > 0:
        plt.scatter(anomalies_idx, test.loc[anomalies_idx].values, s=60, label="Detected Anomalies")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def anomaly_report(model_name: str,
                   test: pd.Series,
                   forecast: pd.Series,
                   mad_thresholds: Tuple[float, ...],
                   ylabel: str,
                   show_plots: bool) -> Tuple[pd.Series, pd.Index, float]:
    residuals = (test - forecast)
    anomalies_idx, used_thr = detect_anomalies_mad(residuals, mad_thresholds)

    y_pred = pd.Series(0, index=test.index, name=f"y_pred_{model_name}")
    y_pred.loc[anomalies_idx] = 1

    print_line(f"{model_name} Anomaly Detection (Median Absolute Deviation on TEST residuals)")
    print(f"[y_pred] Residual MAD thresholds tried: {mad_thresholds}")
    print(f"[y_pred] Used threshold: {used_thr}")
    print(f"[y_pred] Predicted anomalies in TEST: {int(y_pred.sum())} / {len(test)}")

    if show_plots:
        plot_anomalies_generic(
            test=test,
            forecast=forecast,
            anomalies_idx=anomalies_idx,
            ylabel=ylabel,
            title=f"{model_name}: Detected Anomalies (MAD z-score on residuals)"
        )

    return y_pred, anomalies_idx, used_thr


# =========================
# MAIN
# =========================
def main(cfg: Optional[Config] = None) -> None:
    cfg = cfg or Config()
    
    set_seed(42)
    # set_seed(np.random.randint(0, 10_000)) # For non-Reproducibility results

    
    data = load_homec(cfg.csv_path)
    data = preprocess_homec(data)

    daily = build_daily_series(data, cfg.energy_col, use_daily_kwh=cfg.use_daily_kwh)

    ylabel = "Daily Energy (kWh)" if cfg.use_daily_kwh else "Daily Avg Power (kW)"

    # --------- ARIMA baseline ----------
    print_line("1) ARIMA Forecast (Baseline)")
    adf_stationarity_test(daily)

    ar_train, ar_test, ar_fc = arima_forecast(daily, cfg.arima_order_baseline, cfg.baseline_train_ratio)
    mae_a, rmse_a, mse_a = forecast_metrics(ar_test, ar_fc)
    print(f"ARIMA order={cfg.arima_order_baseline} -> MAE: {mae_a:.4f} | RMSE: {rmse_a:.4f} | MSE: {mse_a:.4f}")

    if cfg.show_plots:
        plot_train_test_forecast(ar_train, ar_test, ar_fc, "ARIMA Forecast", ylabel)

    # --------- LSTM baseline ----------
    print_line("2) LSTM Forecast (Baseline)")
    ls_train, ls_test, ls_fc = lstm_forecast_recursive(
        daily,
        n_steps=cfg.lstm_steps_baseline,
        units=cfg.lstm_units,
        epochs=cfg.lstm_epochs,
        batch_size=cfg.lstm_batch,
        train_ratio=cfg.baseline_train_ratio
    )
    mae_l, rmse_l, mse_l = forecast_metrics(ls_test, ls_fc)
    print(f"LSTM steps={cfg.lstm_steps_baseline} units={cfg.lstm_units} -> MAE: {mae_l:.4f} | RMSE: {rmse_l:.4f} | MSE: {mse_l:.4f}")

    if cfg.show_plots:
        plot_train_test_forecast(ls_train, ls_test, ls_fc, "LSTM Forecast (Recursive)", ylabel)

    # --------- HYBRID ----------
    print_line("3) HYBRID Forecast (ARIMA + LSTM-on-residuals)")
    train, val, test = split_train_val_test(daily, cfg.hyb_train_frac, cfg.hyb_val_frac)
    trainval = pd.concat([train, val])

    print_line("HYBRID Step 1: Select ARIMA order using Validation")
    best_arima, best_arima_rmse = select_best_arima(train, val, list(cfg.arima_grid))
    print(f"Best ARIMA: {best_arima} (Val RMSE={best_arima_rmse:.4f})")

    print_line("HYBRID Step 2: Tune residual-LSTM steps using Validation")
    arima_train_fit = ARIMA(train, order=best_arima).fit()
    arima_val_fc = arima_train_fit.forecast(steps=len(val))
    arima_val_fc.index = val.index
    train_resid = (train - arima_train_fit.fittedvalues).dropna()

    best_steps, best_hyb_rmse = tune_residual_lstm_steps(
        train_resid=train_resid,
        arima_val_fc=arima_val_fc,
        val=val,
        steps_grid=list(cfg.resid_steps_grid),
        patience=cfg.early_patience
    )
    print(f"Best residual-LSTM steps: {best_steps} (Val RMSE={best_hyb_rmse:.4f})")

    print_line("HYBRID Step 3: Train final Hybrid on Train+Val and Forecast Test")
    hyb_fc, _ = fit_hybrid_forecast(train, val, test, best_arima, best_steps, cfg.early_patience)
    mae_h, rmse_h, mse_h = forecast_metrics(test, hyb_fc)
    print(f"HYBRID -> MAE: {mae_h:.4f} | RMSE: {rmse_h:.4f} | MSE: {mse_h:.4f}")

    if cfg.show_plots:
        plot_hybrid(train, val, test, hyb_fc, ylabel)
    # --------- ANOMALY DETECTION (3 approaches) ----------
    print_line("Anomaly Detection (ARIMA / LSTM / HYBRID)")

    # A) ARIMA on Train+Val -> Test
    arima_tv_fit = ARIMA(trainval, order=cfg.arima_order_baseline).fit()
    arima_test_fc = arima_tv_fit.forecast(steps=len(test))
    arima_test_fc.index = test.index

    # B) LSTM on Train+Val -> Test
    lstm_tv_fc = lstm_train_forecast_on_split(
        train_series=trainval,
        test_index=test.index,
        n_steps=cfg.lstm_steps_baseline,
        units=cfg.lstm_units,
        epochs=cfg.lstm_epochs,
        batch_size=cfg.lstm_batch
    )

    # C) HYBRID already computed as hyb_fc

    anomaly_report("ARIMA", test, arima_test_fc, cfg.mad_thresholds, ylabel, cfg.show_plots)
    anomaly_report("LSTM", test, lstm_tv_fc, cfg.mad_thresholds, ylabel, cfg.show_plots)
    anomaly_report("HYBRID", test, hyb_fc, cfg.mad_thresholds, ylabel, cfg.show_plots)


if __name__ == "__main__":
    main()
