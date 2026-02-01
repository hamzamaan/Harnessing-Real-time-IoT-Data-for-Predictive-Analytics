# ============================================================
# Includes:
# 1) Load + Preprocess (minute-level)
# 2) Build daily series
# 3) EDA plots (minute + daily)
# ============================================================

import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import zscore
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.filterwarnings("ignore")


# =========================
# CONFIG
# =========================
@dataclass
class Config:
    csv_path: str = "HomeC.csv"
    energy_col: str = "House overall"

    # If you want daily energy (kWh) instead of daily avg power (kW), set True
    use_daily_kwh: bool = False

    # Plots
    show_plots: bool = True

    # Weather columns used in EDA (only plotted if present)
    weather_columns: Tuple[str, ...] = (
        "temperature", "humidity", "visibility", "apparentTemperature", "pressure",
        "windSpeed", "cloudCover", "windBearing", "precipIntensity", "dewPoint", "precipProbability"
    )

    # Appliance columns used in EDA (only plotted if present)
    appliance_columns: Tuple[str, ...] = (
        "Dishwasher", "Home office", "Fridge", "Wine cellar", "Garage door",
        "Barn", "Well", "Microwave", "Living room", "Furnace", "Kitchen"
    )


# =========================
# HELPERS
# =========================
def print_line(title: str) -> None:
    print("\n" + "=" * len(title))
    print(title)
    print("=" * len(title))


def safe_max_lags(n: int, desired_lags: int = 30) -> int:
    return max(1, min(desired_lags, (n // 2) - 1))


# =========================
# LOAD + PREPROCESS
# =========================
def load_homec(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[:-1]  # last row often messy in this dataset

    # Original logic you used:
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df["time"] = pd.date_range("2016-01-01 05:00", periods=len(df), freq="min")
    df = df.set_index("time")
    return df


def preprocess_homec(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # remove " [kW]" suffix from columns
    df.columns = [c.replace(" [kW]", "") for c in df.columns]

    # merge furnace and kitchen splits if present
    if {"Furnace 1", "Furnace 2"}.issubset(df.columns):
        df["Furnace"] = df[["Furnace 1", "Furnace 2"]].sum(axis=1)

    kitchen_parts = [c for c in ("Kitchen 12", "Kitchen 14", "Kitchen 38") if c in df.columns]
    if len(kitchen_parts) > 0:
        df["Kitchen"] = df[kitchen_parts].sum(axis=1)

    # drop unused cols if present
    drop_cols = [c for c in ("Furnace 1", "Furnace 2", "Kitchen 12", "Kitchen 14", "Kitchen 38", "icon", "summary")
                 if c in df.columns]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # fix cloudCover
    if "cloudCover" in df.columns:
        df["cloudCover"] = pd.to_numeric(df["cloudCover"], errors="coerce")
        df["cloudCover"] = df["cloudCover"].bfill().ffill()

    return df


def build_daily_series(df: pd.DataFrame, col: str, use_daily_kwh: bool = False) -> pd.Series:
    """
    If use_daily_kwh=False: daily mean kW (average power)
    If use_daily_kwh=True : daily kWh (minute kW summed * 1/60)
    """
    s = df[col].copy()

    if not use_daily_kwh:
        return s.resample("D").mean().dropna()

    return (s.resample("D").sum() * (1 / 60)).dropna()


# =========================
# EDA
# =========================
def eda_weather_corr(df: pd.DataFrame, weather_cols: List[str]) -> None:
    cols = [c for c in weather_cols if c in df.columns]
    if len(cols) == 0:
        print("[EDA] No weather columns found to plot.")
        return
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm")
    plt.title("Weather Feature Correlation")
    plt.tight_layout()
    plt.show()


def eda_energy_corr(df: pd.DataFrame, first_n: int = 15) -> None:
    cols = df.columns[:first_n]
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm")
    plt.title("Energy Feature Correlation (first columns)")
    plt.tight_layout()
    plt.show()


def eda_daily_plot(series_daily: pd.Series, ylabel: str) -> None:
    plt.figure(figsize=(15, 4))
    plt.plot(series_daily)
    plt.title("Daily Energy Usage")
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def eda_resample_trends(df: pd.DataFrame, col: str, ylabel: str) -> None:
    daily = df[col].resample("D").mean()
    weekly = df[col].resample("W").mean()
    monthly = df[col].resample("M").mean()

    plt.figure()
    daily.plot(title="Daily Energy Usage")
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure()
    weekly.plot(title="Weekly Energy Usage")
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure()
    monthly.plot(title="Monthly Energy Usage")
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def eda_appliance_breakdown(df: pd.DataFrame, appliance_cols: List[str]) -> None:
    cols = [c for c in appliance_cols if c in df.columns]
    if len(cols) == 0:
        print("[EDA] No appliance columns found for breakdown plot.")
        return

    axes = df[cols].resample("D").mean().plot(
        subplots=True, layout=(4, 3), figsize=(18, 10),
        sharex=True, title="Daily Average Appliance Usage"
    )

    for ax in axes.flatten():
        ax.set_ylabel("Average Power (kW)")
    for ax in axes.flatten()[-3:]:
        ax.set_xlabel("Date")

    plt.tight_layout()
    plt.show()


def eda_distributions(df: pd.DataFrame, features: List[str]) -> None:
    for f in features:
        if f not in df.columns:
            continue
        plt.figure()
        sns.histplot(df[f].dropna(), kde=True, bins=40)
        plt.title(f"Distribution of {f}")
        plt.xlabel(f)
        plt.tight_layout()
        plt.show()


def eda_time_patterns(df: pd.DataFrame, energy_col: str) -> None:
    tmp = df.copy()
    tmp["hour"] = tmp.index.hour
    hourly_usage = tmp.groupby("hour")[energy_col].mean()

    plt.figure()
    hourly_usage.plot(marker="o")
    plt.title("Average Energy Usage by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("kW")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    tmp["weekday"] = tmp.index.weekday
    tmp["is_weekend"] = (tmp["weekday"] >= 5).astype(int)
    weekend_usage = tmp.groupby("is_weekend")[energy_col].mean()

    plt.figure()
    sns.barplot(x=["Weekday", "Weekend"], y=weekend_usage.values)
    plt.title("Average Energy Usage: Weekday vs Weekend")
    plt.ylabel("kW")
    plt.tight_layout()
    plt.show()


def eda_weather_scatter(df: pd.DataFrame, energy_col: str, weather_features: List[str]) -> None:
    feats = [f for f in weather_features if f in df.columns]
    if len(feats) == 0:
        print("[EDA] No weather features found for scatter plots.")
        return

    for f in feats:
        plt.figure()
        sns.scatterplot(x=df[f], y=df[energy_col], alpha=0.35)
        plt.title(f"House Energy vs {f}")
        plt.xlabel(f)
        plt.ylabel(f"{energy_col} (kW)")
        plt.tight_layout()
        plt.show()


def eda_heatmap_and_boxplots(df: pd.DataFrame, energy_col: str, weather_features: List[str]) -> None:
    feats = [f for f in weather_features if f in df.columns]
    combined = df[[energy_col] + feats].dropna()

    if combined.shape[1] >= 2:
        plt.figure(figsize=(10, 8))
        sns.heatmap(combined.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap: Energy vs Weather")
        plt.tight_layout()
        plt.show()

    tmp = df.copy()
    tmp["month"] = tmp.index.month
    tmp["day_name"] = tmp.index.day_name()

    plt.figure()
    sns.boxplot(x="month", y=energy_col, data=tmp)
    plt.title("Monthly Distribution of Energy Usage")
    plt.xlabel("Month")
    plt.ylabel("House Overall Power (kW)")
    plt.tight_layout()
    plt.show()

    plt.figure()
    sns.boxplot(
        x="day_name", y=energy_col, data=tmp,
        order=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    plt.title("Energy Usage by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("House Overall Power (kW)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def eda_rolling_stats(series_daily: pd.Series, window: int = 30) -> None:
    rolling_mean = series_daily.rolling(window=window).mean()
    rolling_std = series_daily.rolling(window=window).std()

    plt.figure()
    plt.plot(series_daily, label="Daily Average Usage")
    plt.plot(rolling_mean, label=f"{window}-Day Rolling Mean", color="red")
    plt.plot(rolling_std, label=f"{window}-Day Rolling Std Dev", color="orange")
    plt.title(f"Rolling Mean and Std Dev ({window}-Day Window)")
    plt.xlabel("Date")
    plt.ylabel("Average Power (kW)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def eda_acf_pacf(series_daily: pd.Series, desired_lags: int = 30) -> None:
    x = series_daily.dropna()
    max_lags = safe_max_lags(len(x), desired_lags)

    fig1 = plot_acf(x, lags=max_lags)
    ax1 = fig1.axes[0]
    ax1.set_title(f"ACF (Daily Energy) - lags={max_lags}")
    ax1.set_xlabel("Lag (days)")
    ax1.set_ylabel("Autocorrelation")
    ax1.grid(True)
    plt.tight_layout()
    plt.show()

    fig2 = plot_pacf(x, lags=max_lags)
    ax2 = fig2.axes[0]
    ax2.set_title(f"PACF (Daily Energy) - lags={max_lags}")
    ax2.set_xlabel("Lag (days)")
    ax2.set_ylabel("Partial Autocorrelation")
    ax2.grid(True)
    plt.tight_layout()
    plt.show()


def eda_pairplot(df: pd.DataFrame, cols: List[str], sample_n: int = 1000) -> None:
    use_cols = [c for c in cols if c in df.columns]
    if len(use_cols) < 2:
        print("[EDA] Not enough columns for pairplot.")
        return
    sample_df = df[use_cols].dropna()
    if len(sample_df) > sample_n:
        sample_df = sample_df.sample(sample_n, random_state=42)
    sns.pairplot(sample_df)
    plt.suptitle("Pairwise Relationships (sample)", y=1.02)
    plt.show()


def eda_monthly_correlation(df: pd.DataFrame, energy_col: str) -> None:
    needed = [energy_col, "temperature", "humidity"]
    if not all(c in df.columns for c in needed):
        print("[EDA] Monthly correlation plot skipped (missing temperature/humidity).")
        return

    monthly_corr = (
        df.groupby(df.index.month)[[energy_col, "temperature", "humidity"]]
        .corr()
        .unstack()
        .iloc[:, 1]
    )

    monthly_corr.plot(marker="o")
    plt.title("Monthly Correlation Between Energy and Weather")
    plt.xlabel("Month")
    plt.ylabel("Correlation (r)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def eda_zscore_outliers(df: pd.DataFrame, energy_col: str) -> None:
    series = df[energy_col].dropna()
    z = np.abs(zscore(series))
    outliers = series[z > 3]

    plt.figure()
    plt.plot(df[energy_col], label="House Overall Usage")
    plt.scatter(outliers.index, outliers.values, color="red", label="Z-score Outliers (|z|>3)")
    plt.title("Outlier Detection (Z-score)")
    plt.xlabel("Date")
    plt.ylabel("Power (kW)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def run_eda_suite(df: pd.DataFrame, daily: pd.Series, cfg: Config) -> None:
    if not cfg.show_plots:
        return

    print_line("EDA")

    eda_weather_corr(df, list(cfg.weather_columns))
    eda_energy_corr(df, first_n=15)

    ylabel = "Daily Avg Power (kW)" if not cfg.use_daily_kwh else "Daily Energy (kWh)"
    eda_daily_plot(daily, ylabel=ylabel)

    eda_resample_trends(df, cfg.energy_col, ylabel="kW")
    eda_appliance_breakdown(df, list(cfg.appliance_columns))
    eda_distributions(df, [cfg.energy_col, "temperature", "humidity", "pressure"])
    eda_time_patterns(df, cfg.energy_col)

    weather_feats = ["temperature", "humidity", "pressure", "windSpeed", "cloudCover"]
    eda_weather_scatter(df, cfg.energy_col, weather_feats)
    eda_heatmap_and_boxplots(df, cfg.energy_col, weather_feats)

    eda_rolling_stats(daily, window=30)
    eda_acf_pacf(daily, desired_lags=30)

    eda_pairplot(df, [cfg.energy_col, "temperature", "humidity", "pressure", "cloudCover"], sample_n=1000)

    eda_monthly_correlation(df, cfg.energy_col)
    eda_zscore_outliers(df, cfg.energy_col)


# =========================
# MAIN
# =========================
def main(cfg: Optional[Config] = None) -> None:
    cfg = cfg or Config()

    
    data = load_homec(cfg.csv_path)
    data = preprocess_homec(data)

    daily = build_daily_series(data, cfg.energy_col, use_daily_kwh=cfg.use_daily_kwh)
    ylabel = "Daily Energy (kWh)" if cfg.use_daily_kwh else "Daily Avg Power (kW)"
    print(f"Daily points: {len(daily)} | {daily.index.min().date()} → {daily.index.max().date()}")

    run_eda_suite(data, daily, cfg)


if __name__ == "__main__":
    main()
