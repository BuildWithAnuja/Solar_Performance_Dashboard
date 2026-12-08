# ☀️ Utility-Scale Solar Performance & Fault Detection Suite

An end-to-end SCADA telemetry analytics pipeline and Power BI operational monitoring dashboard designed to detect inverter underperformance, quantify MWh/revenue losses, and automate CMMS maintenance ticketing.

## 🎯 Business Problem
In utility-scale solar PV operations, silent asset degradation (string outages, inverter clipping, thermal derating, and sensor drift) often goes unnoticed in high-level daily yield reports. Operations & Maintenance (O&M) teams need automated, physics-informed anomaly detection to prioritize field dispatches and protect plant availability.

## 🏗️ Architecture & Tech Stack
* **Data Engineering & ML (Python):** `pandas`, `numpy`, `scikit-learn` (Random Forest Regressor)
* **BI & Data Modeling (Power BI):** Star-schema modeling, custom DAX KPIs, conditional formatting, and CMMS dispatch logic.
* **Dataset:** Utility-scale solar generation and weather sensor telemetry (15-minute SCADA intervals across 22 inverters).

## ⚙️ Methodology
1. **SCADA Data Cleaning & Filtering:** Merged inverter generation logs with weather station telemetry on `DATE_TIME`. Filtered out nighttime noise (`IRRADIATION > 0.05 kW/m²`) and engineered `INVERTER_EFFICIENCY_PCT` (`AC_POWER / DC_POWER`).
2. **ML Baseline Modeling:** Trained a `RandomForestRegressor` using `IRRADIATION`, `MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, and `HOUR` to predict `EXPECTED_AC_POWER` under healthy operating conditions.
3. **Fault Classification & Loss Quantification:** Flagged intervals where `AC_POWER < 0.75 * EXPECTED_AC_POWER` as `Fault / Underperformance` and calculated exact `POWER_LOSS_KW` and `GENERATION_LOSS_KWH`.
4. **Operational BI Suite:** Built a 3-page Power BI dashboard translating raw telemetry into Executive KPIs, CMMS fault logs, and SCADA thermal validation charts.

## 📊 Dashboard Preview
*(Insert 3 high-resolution screenshots of your Power BI pages here)*

* **Page 1 – Executive Portfolio Overview:** Tracks Technical Availability %, MWh Yield, Estimated Revenue Loss, and worst-performing assets.
* **Page 2 – Inverter Fault & CMMS Diagnostics:** Compares Actual vs. ML-Expected power curves, maps fault frequency by hour/inverter, and generates prioritized technician dispatch logs.
* **Page 3 – SCADA Telemetry & Thermal Validation:** Visualizes Irradiance-to-Power linearity and quantifies high-temperature efficiency derating.

## 🔍 Key Insights Uncovered
* **Targeted Asset Recovery:** Identified that 3 specific inverters accounted for over 40% of total plant generation losses due to recurring midday trips.
* **Thermal Derating Impact:** Confirmed a measurable drop in conversion efficiency once module temperatures exceeded 45°C, validating the need for active cooling/airflow inspections.
* **Actionable O&M Triage:** Separated complete inverter offline events (`AC_POWER = 0`) from partial string underperformance, allowing O&M teams to triage remote resets vs. on-site truck rolls.

## 🚀 How to Run
1. Clone this repository.
2. Run `notebooks/01_scada_ml_pipeline.ipynb` to generate `Solar_Plant_Performance_Cleaned.csv`.
3. Open `dashboard/Solar_Performance_Suite.pbix` in Power BI Desktop and refresh the data source path.
