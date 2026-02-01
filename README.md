# Smart Home Energy Forecasting + Anomaly Detection (ARIMA / LSTM / Hybrid)

This repository contains my MSc thesis code for:

1. **Exploratory Data Analysis (EDA)** on the HomeC smart-home dataset
2. **Daily energy forecasting** using **ARIMA**, **LSTM**, and **Hybrid (ARIMA + LSTM-on-residuals)**
3. **Residual-based anomaly detection** using **MAD (Median Absolute Deviation)**

✅ **Recommended: Run on Google Colab** (easiest setup)  
✅ **Optional: Run locally** (Windows/Linux/macOS)

---

## Repository Files

- `EDA.py`  
  Exploratory analysis + plots

- `models_anomaly_core_code.py`  
  Runs:
  - preprocessing + daily aggregation
  - ARIMA forecasting (baseline)
  - LSTM forecasting (baseline)
  - Hybrid forecasting (ARIMA + residual-LSTM)
  - anomaly detection (MAD on TEST residuals) for ARIMA/LSTM/Hybrid

- `HomeC.csv`
   
  - Need to extract dataset from .rar File.
  - Dataset file (minute-level smart home energy + weather).  
  - **Keep this in the same folder** as the scripts (or update the `csv_path` inside the code).

- `requirements.txt`  
  - Dependencies (used for local runs, and can also be used in Colab)

---

## ✅ Recommended: Run on Google Colab

### 1) Upload files to Colab

Upload these 3 files to the Colab session:

- `EDA.py`
- `models_anomaly_core_code.py`
- `HomeC.csv`
