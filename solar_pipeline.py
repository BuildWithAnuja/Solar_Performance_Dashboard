import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. File Paths (Points directly to C:\Users\anuja\Downloads\solar-performance-fault-detection\data\raw)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

gen_path = os.path.join(RAW_DIR, "Plant_1_Generation_Data.csv")
weather_path = os.path.join(RAW_DIR, "Plant_1_Weather_Sensor_Data.csv")

print("Loading SCADA telemetry datasets...")
gen_df = pd.read_csv(gen_path)
weather_df = pd.read_csv(weather_path)

# 2. Timestamp Standardization & Merging
gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], format="%d-%m-%Y %H:%M")
weather_df["DATE_TIME"] = pd.to_datetime(weather_df["DATE_TIME"], format="%Y-%m-%d %H:%M:%S")

# Drop redundant PLANT_ID from weather before merge
weather_clean = weather_df.drop(columns=["PLANT_ID", "SOURCE_KEY"]).rename(
    columns={
        "AMBIENT_TEMPERATURE": "Ambient_Temp_C",
        "MODULE_TEMPERATURE": "Module_Temp_C",
        "IRRADIATION": "Irradiation_kWm2"
    }
)

# Merge inverter telemetry with weather station data
df = pd.merge(gen_df, weather_clean, on="DATE_TIME", how="inner")

# Create readable Inverter Short IDs (e.g., INV-01 to INV-22) alongside raw SOURCE_KEY
unique_inverters = sorted(df["SOURCE_KEY"].unique())
inv_map = {key: f"INV-{i+1:02d}" for i, key in enumerate(unique_inverters)}
df["Inverter_ID"] = df["SOURCE_KEY"].map(inv_map)

# 3. Domain Data Cleaning & Feature Engineering
# Fix Plant 1 DC Power scaling quirk (recorded at 10x scale relative to AC kW)
df["DC_Power_kW"] = df["DC_POWER"] / 10.0
df["AC_Power_kW"] = df["AC_POWER"]

# Time features
df["Date"] = df["DATE_TIME"].dt.date
df["Hour"] = df["DATE_TIME"].dt.hour
df["Daylight_Flag"] = np.where(df["Irradiation_kWm2"] > 0.05, 1, 0)

# Thermal delta (Module heating above ambient)
df["Temp_Delta_C"] = df["Module_Temp_C"] - df["Ambient_Temp_C"]

# Inverter Conversion Efficiency (%) - valid only during active generation
df["Inverter_Efficiency_Pct"] = np.where(
    (df["DC_Power_kW"] > 1.0) & (df["AC_Power_kW"] > 0),
    (df["AC_Power_kW"] / df["DC_Power_kW"]) * 100.0,
    np.nan
)
# Clip sensor noise outliers above 100%
df["Inverter_Efficiency_Pct"] = df["Inverter_Efficiency_Pct"].clip(upper=100.0)

# 4. Machine Learning: Expected AC Power Digital Twin (Random Forest)
# Train on healthy daytime operation where inverter is actively producing (>5 kW)
healthy_mask = (df["Daylight_Flag"] == 1) & (df["AC_Power_kW"] > 5.0)
train_df = df[healthy_mask].copy()

# Encode Inverter_ID numerically for the model
df["Inverter_Code"] = df["Inverter_ID"].astype("category").cat.codes
train_df["Inverter_Code"] = df.loc[healthy_mask, "Inverter_Code"]

features = ["Irradiation_kWm2", "Ambient_Temp_C", "Module_Temp_C", "Hour", "Inverter_Code"]
target = "AC_Power_kW"

print("Training Random Forest expected power model...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(train_df[features], train_df[target])

# Evaluate model fit on healthy baseline
preds_train = rf_model.predict(train_df[features])
print(f"Model Baseline R2 Score: {r2_score(train_df[target], preds_train):.4f}")
print(f"Model Baseline MAE: {mean_absolute_error(train_df[target], preds_train):.2f} kW")

# Predict Expected AC Power across entire dataset (zero out at night)
df["Expected_AC_Power_kW"] = np.where(
    df["Daylight_Flag"] == 1,
    rf_model.predict(df[features]),
    0.0
)

# 5. Fault Detection, Availability & Generation Loss Quantification
# Power shortfall (only count positive losses when actual < expected)
df["Power_Shortfall_kW"] = np.maximum(0.0, df["Expected_AC_Power_kW"] - df["AC_Power_kW"])

# Performance Index (Actual / Expected) during daylight
df["Performance_Index"] = np.where(
    df["Expected_AC_Power_kW"] > 10.0,
    df["AC_Power_kW"] / df["Expected_AC_Power_kW"],
    1.0
)

# Fault Classification Logic
conditions = [
    (df["Daylight_Flag"] == 0),
    (df["Daylight_Flag"] == 1) & (df["Expected_AC_Power_kW"] > 15.0) & (df["AC_Power_kW"] <= 0.5),
    (df["Daylight_Flag"] == 1) & (df["Expected_AC_Power_kW"] > 15.0) & (df["Performance_Index"] < 0.80),
    (df["Daylight_Flag"] == 1) & (df["Module_Temp_C"] > 55.0) & (df["Performance_Index"] < 0.92)
]
choices = [
    "Night / Standby",
    "Critical Outage (Trip)",
    "Underperformance / Derating",
    "Thermal Derating Warning"
]
df["Operational_Status"] = np.select(conditions, choices, default="Normal Operation")

# Availability Flag (1 = Available during daylight, 0 = Forced Outage)
df["Is_Available"] = np.where(
    df["Daylight_Flag"] == 0,
    np.nan,
    np.where(df["Operational_Status"] == "Critical Outage (Trip)", 0, 1)
)

# Energy calculations per 15-minute interval (0.25 hours)
df["Actual_Energy_kWh"] = df["AC_Power_kW"] * 0.25
df["Expected_Energy_kWh"] = df["Expected_AC_Power_kW"] * 0.25
df["Lost_Energy_kWh"] = np.where(
    df["Operational_Status"].isin(["Critical Outage (Trip)", "Underperformance / Derating", "Thermal Derating Warning"]),
    df["Power_Shortfall_kW"] * 0.25,
    0.0
)

# 6. Export Clean SCADA Telemetry CSV for Power BI
output_telemetry = os.path.join(PROCESSED_DIR, "solar_scada_cleaned.csv")
export_cols = [
    "DATE_TIME", "Date", "Hour", "PLANT_ID", "Inverter_ID", "SOURCE_KEY",
    "Irradiation_kWm2", "Ambient_Temp_C", "Module_Temp_C", "Temp_Delta_C",
    "DC_Power_kW", "AC_Power_kW", "Expected_AC_Power_kW", "Power_Shortfall_kW",
    "Inverter_Efficiency_Pct", "Performance_Index", "Operational_Status",
    "Daylight_Flag", "Is_Available", "Actual_Energy_kWh", "Expected_Energy_kWh",
    "Lost_Energy_kWh", "DAILY_YIELD", "TOTAL_YIELD"
]
df[export_cols].to_csv(output_telemetry, index=False)
print(f"Exported cleaned telemetry data to: {output_telemetry} ({len(df):,} rows)")

# 7. Generate Automated CMMS Maintenance Ticket Log (Consecutive Fault Events)
df_sorted = df.sort_values(["Inverter_ID", "DATE_TIME"]).copy()
df_sorted["Is_Fault"] = df_sorted["Operational_Status"].isin([
    "Critical Outage (Trip)", "Underperformance / Derating"
])
# Identify contiguous fault blocks per inverter
df_sorted["Fault_Block"] = (
    df_sorted["Is_Fault"] != df_sorted.groupby("Inverter_ID")["Is_Fault"].shift(1)
).cumsum()

fault_events = (
    df_sorted[df_sorted["Is_Fault"]]
    .groupby(["Inverter_ID", "Fault_Block", "Operational_Status"], as_index=False)
    .agg(
        Start_Time=("DATE_TIME", "min"),
        End_Time=("DATE_TIME", "max"),
        Intervals=("DATE_TIME", "count"),
        Total_Lost_kWh=("Lost_Energy_kWh", "sum"),
        Peak_Irradiation=("Irradiation_kWm2", "max"),
        Max_Module_Temp=("Module_Temp_C", "max")
    )
)

# Filter out single 15-min transient sensor glitches (keep >= 30 mins / 2 intervals)
fault_events = fault_events[fault_events["Intervals"] >= 2].copy()
fault_events["Duration_Hours"] = fault_events["Intervals"] * 0.25
fault_events = fault_events.sort_values("Total_Lost_kWh", ascending=False).reset_index(drop=True)
fault_events["Ticket_ID"] = [f"CMMS-{1001 + i}" for i in range(len(fault_events))]
fault_events["Priority"] = np.where(
    fault_events["Total_Lost_kWh"] > 200, "High",
    np.where(fault_events["Total_Lost_kWh"] > 50, "Medium", "Low")
)

output_cmms = os.path.join(PROCESSED_DIR, "cmms_maintenance_tickets.csv")
cmms_cols = [
    "Ticket_ID", "Inverter_ID", "Operational_Status", "Priority",
    "Start_Time", "End_Time", "Duration_Hours", "Total_Lost_kWh",
    "Peak_Irradiation", "Max_Module_Temp"
]
fault_events[cmms_cols].to_csv(output_cmms, index=False)
print(f"Exported CMMS maintenance tickets to: {output_cmms} ({len(fault_events)} tickets)")
