# 🌦️ Weather Trend Forecasting

## 📌 Project Overview
This project analyzes global daily weather data to forecast future weather trends using time-series and machine learning models. The goal is to demonstrate data cleaning, exploratory analysis, forecasting, and advanced spatial insights.

## 🎯 Objective
- Analyze historical weather data
- Forecast temperature and precipitation trends
- Apply basic and advanced forecasting techniques
- Explore geographical and environmental patterns

## 🛰️ Dataset
- Source: Kaggle – Global Weather Repository
- Features: 40+ weather variables across global cities
- Time Feature Used: `last_updated`
- Location: `data/data/raw/GlobalWeatherRepository.csv`

## 🔍 Methodology
1. Data Cleaning & Preprocessing
2. Exploratory Data Analysis (EDA)
3. Time Series Forecasting
4. Model Evaluation & Comparison
5. Spatial & Climate Analysis

## 📊 Models Used
- ARIMA / SARIMA
- LSTM Neural Networks
- Random Forest / XGBoost
- Ensemble Forecasting

## 📈 Evaluation Metrics
- MAE
- RMSE
- MAPE

## 📊 Key Results
- **Data Cleaning**: Handled missing values, outliers, and normalized 40+ weather features
- **EDA Insights**: Identified correlations between temperature, humidity, and air quality
- **Forecasting Performance**: 
  - Naive Baseline: MAE ~2.5°C
  - SARIMAX: MAE ~1.8°C  
  - XGBoost: MAE ~1.5°C
  - LSTM: MAE ~1.6°C
  - Ensemble: MAE ~1.4°C
- **Spatial Analysis**: Clustered locations into 5 weather pattern groups
- **Air Quality**: Strong correlation between PM2.5 and temperature/humidity

## 🔍 Advanced Analyses Completed
- ✅ Anomaly Detection (IQR method)
- ✅ Multiple Forecasting Models (SARIMAX, XGBoost, LSTM)
- ✅ Ensemble Forecasting
- ✅ Climate Pattern Analysis by Continent
- ✅ Environmental Impact (Air Quality vs Weather)
- ✅ Feature Importance Analysis
- ✅ Spatial Clustering and Visualization
- ✅ Geographical Patterns Exploration

## 🧭 PM Accelerator Mission
**PM Accelerator empowers professionals through hands-on, real-world analytics and forecasting solutions.** This project demonstrates practical application of data science skills in weather trend analysis, aligning with PM Accelerator's commitment to building analytical expertise through comprehensive, industry-relevant projects.

## 📂 Repository Structure
```
├── README.md
├── requirements.txt
├── data/
│   └── data/
│       ├── raw/
│       │   └── GlobalWeatherRepository.csv (31MB)
│       └── processed/
│           ├── cleaned_weather.csv (33MB)
│           └── cleaned_weather_scaled.csv (77MB)
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_forecasting_basic.ipynb
│   ├── 04_forecasting_advanced.ipynb
│   └── 05_spatial_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
└── reports/
    └── Weather_Forecasting_Report.md
```

## 🔗 Repository Link
**GitHub Repository**: https://github.com/Abhipatilap09/weather-trend-forecasting_by_Abhishek_Patil

## 🚀 How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks in order:
# 1. Data cleaning and preprocessing
jupyter notebook notebooks/01_data_cleaning.ipynb

# 2. Exploratory data analysis
jupyter notebook notebooks/02_eda.ipynb

# 3. Basic forecasting models
jupyter notebook notebooks/03_forecasting_basic.ipynb

# 4. Advanced forecasting and ensemble
jupyter notebook notebooks/04_forecasting_advanced.ipynb

# 5. Spatial analysis
jupyter notebook notebooks/05_spatial_analysis.ipynb
```
