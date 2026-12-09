#!/usr/bin/env python
# coding: utf-8

# In[2]:


# p3t1_rgs2_random_forest  # Code block name
import logging  # Standard logging module for shared rgs1/rgs2 log file
from pathlib import Path  # Path handling across project, artifacts, and shared log folders
import joblib  # Serialize fitted rgs2 pipeline for comparison and interactive inference
import numpy as np  # NumPy for numerical checks
import pandas as pd  # Pandas for tabular data loading and manipulation
from sklearn.compose import ColumnTransformer  # Apply distinct preprocessing to numeric and categorical features
from sklearn.ensemble import RandomForestRegressor  # Non-linear ensemble regressor for rgs2
from sklearn.impute import SimpleImputer  # Impute missing values cleanly inside pipeline
from sklearn.metrics import mean_absolute_error, r2_score  # Exclusive regression metrics: MAE and R2
from sklearn.pipeline import Pipeline  # Bundle preprocessing and regressor to prevent leakage
from sklearn.preprocessing import OneHotEncoder  # Encode categorical features safely on unseen values

# 1. Configure shared regression log file (p3t1_rgs1_rgs2.log) matching cls1/cls2 pattern
log_path = Path(r"C:\Users\ASUS\NUSNotebooks\M33_CapstoneProject\logs\p3t1_rgs1_rgs2.log")  # Shared log file path
log_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure logs directory exists

logger = logging.getLogger("p3t1_rgs1_rgs2")  # Retrieve shared regression logger
logger.setLevel(logging.INFO)  # Capture INFO and higher messages
logger.propagate = False  # Avoid duplicate messages in root logger

if not logger.handlers:  # Attach file and stream handlers only if not already present
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")  # Append to shared p3t1_rgs1_rgs2.log file
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Set file log format
    sh = logging.StreamHandler()  # Echo logs to notebook output stream
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Set stream log format
    logger.addHandler(fh)  # Attach file handler
    logger.addHandler(sh)  # Attach stream handler

# 2. Locate and load the dataset cleanly inside this notebook kernel
search_roots = [  # Candidate directories to search for the Q1Q2 dataset
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"),  # Exact data folder path
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"),  # Exact capstone root folder
    Path("."),  # Current working directory
    Path(".."),  # Parent directory
    Path("../Instructions&Data"),  # Sibling Instructions&Data directory
    Path("../../Instructions&Data"),  # Two levels up Instructions&Data directory
]  # End search_roots list

matches = []  # Collect matching file paths across search roots
for root in search_roots:  # Iterate over each candidate directory
    if root.exists():  # Check directory exists before searching
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate resolved paths in order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV files when available
data_path = csv_matches[0] if csv_matches else (unique_matches[0] if unique_matches else None)  # Select best match

if data_path is None:  # Stop with clear message if dataset is missing
    raise FileNotFoundError("Could not find Traffic_Volume_HighRisk_Q1Q2* in expected project folders.")  # Raise error

df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)  # Load dataset

# 3. Sort chronologically by timestamp if present (raw timestamps stay out of X)
time_col = (  # Select best available timestamp column for sorting
    "date_time_parsed" if "date_time_parsed" in df.columns  # Prefer parsed timestamp column
    else ("date_time" if "date_time" in df.columns else None)  # Fallback to raw date_time column
)  # End time_col selection

if time_col is not None:  # Sort rows chronologically when timestamp column exists
    df["_sort_dt"] = pd.to_datetime(df[time_col], errors="coerce")  # Convert timestamp column to datetime
    df = df.sort_values("_sort_dt").reset_index(drop=True)  # Sort chronologically and reset row index

# 4. Compute travel_time_min proxy (18.0-min baseline; congestion_4tier primary, weather minor)
alpha_traffic_map = {  # Primary congestion delay coefficients across 4 tiers
    "Free-Flow": 0.00, "Free-flow": 0.00, "free-flow": 0.00, "free_flow": 0.00, 0: 0.00,  # Free-Flow tier (0% extra)
    "Moderate": 0.20,  "moderate": 0.20,  1: 0.20,  # Moderate congestion tier (+20%)
    "Heavy": 0.55,     "heavy": 0.55,     2: 0.55,  # Heavy congestion tier (+55%)
    "Severe": 1.10,    "severe": 1.10,    3: 1.10,  # Severe congestion tier (+110%)
}  # End alpha_traffic_map

alpha_weather_map = {  # Secondary, low-weight weather delay modifiers
    "Clear": 0.00,  # Clear weather (0% extra)
    "Clouds": 0.02,  # Cloudy (+2%)
    "Mist": 0.03,  # Mist (+3%)
    "Haze": 0.03,  # Haze (+3%)
    "Drizzle": 0.04,  # Drizzle (+4%)
    "Fog": 0.05,  # Fog (+5%)
    "Smoke": 0.05,  # Smoke (+5%)
    "Rain": 0.08,  # Rain (+8%)
    "Snow": 0.12,  # Snow (+12%)
    "Thunderstorm": 0.10,  # Thunderstorm (+10%)
    "Squall": 0.10,  # Squall (+10%)
}  # End alpha_weather_map

alpha_traffic = df["congestion_4tier"].map(alpha_traffic_map)  # Map congestion_4tier to primary delay weight
if alpha_traffic.isna().any():  # Fail fast if any congestion_4tier label was unmapped
    unmapped_t = df.loc[alpha_traffic.isna(), "congestion_4tier"].unique().tolist()  # Collect unmapped values
    raise ValueError(f"Unmapped congestion_4tier values found: {unmapped_t}")  # Raise descriptive error

if "weather_main" in df.columns:  # Map weather_main if available
    alpha_weather = df["weather_main"].map(alpha_weather_map).fillna(0.02)  # Default unknown weather to minor +2%
else:  # Fallback if weather_main is absent
    alpha_weather = pd.Series(0.0, index=df.index)  # Zero weather modifier fallback

BASELINE_MIN = 18.0  # Corridor baseline travel time (minutes) under clear traffic + clear weather
df["travel_time_min"] = BASELINE_MIN * (1.0 + alpha_traffic) * (1.0 + alpha_weather)  # Compute proxy target

# 5. Enforce strict feature guardrails and build chronological 80/20 split
forbidden_and_target_cols = {  # Strictly forbidden columns in feature matrix X
    "travel_time_min",  # Regression target
    "congestion_4tier",  # Proxy source column
    "congestion_category",  # Forbidden congestion column
    "traffic_volume",  # Forbidden volume column
    "traffic_volume_01",  # Forbidden normalized volume column
    "high_risk",  # Forbidden binary classification target
    "date_time",  # Raw timestamp column
    "date_time_parsed",  # Parsed timestamp column
    "_sort_dt",  # Internal sorting helper column
}  # End forbidden_and_target_cols

feature_cols = [c for c in df.columns if c not in forbidden_and_target_cols]  # Safe feature list
assert len(set(feature_cols).intersection(forbidden_and_target_cols)) == 0, "Leakage guardrail violated!"  # Assert zero leakage

X = df[feature_cols].copy()  # Safe feature matrix X
y = df["travel_time_min"].copy()  # Target Series y

split_idx = int(len(df) * 0.80)  # Compute 80/20 chronological split boundary
X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()  # Earlier 80% train and later 20% test
y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()  # Corresponding target splits

# 6. Build preprocessing pipeline for rgs2 (trees do not require scaling)
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()  # Numeric columns
cat_cols = [c for c in X_train.columns if c not in num_cols]  # Categorical/boolean/object columns

num_transformer = Pipeline(steps=[  # Numeric preprocessing steps
    ("imputer", SimpleImputer(strategy="median")),  # Median imputation for numeric missing values
])  # End num_transformer

cat_transformer = Pipeline(steps=[  # Categorical preprocessing steps
    ("imputer", SimpleImputer(strategy="most_frequent")),  # Most-frequent imputation for categorical missing values
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),  # One-hot encode unseen categories safely
])  # End cat_transformer

preprocessor = ColumnTransformer(  # Combine numeric and categorical preprocessing
    transformers=[  # List of column transformers
        ("num", num_transformer, num_cols),  # Apply numeric pipeline to numeric columns
        ("cat", cat_transformer, cat_cols),  # Apply categorical pipeline to categorical columns
    ],  # End transformers list
    remainder="drop",  # Drop any unlisted columns safely
)  # End preprocessor

# 7. Configure and train rgs2 (regularized RandomForestRegressor)
rf_model = RandomForestRegressor(  # Non-linear ensemble model with depth/leaf guardrails
    n_estimators=200,  # Number of trees in the forest
    max_depth=14,  # Cap tree depth to prevent overfitting
    min_samples_split=10,  # Minimum samples required to split an internal node
    min_samples_leaf=5,  # Minimum samples required at a leaf node
    n_jobs=-1,  # Use all available CPU cores
    random_state=42,  # Reproducible random seed
)  # End rf_model

rgs2_pipeline = Pipeline(steps=[  # End-to-end rgs2 pipeline
    ("preprocessor", preprocessor),  # Fit preprocessing strictly on X_train
    ("model", rf_model),  # Fit non-linear regressor
])  # End rgs2_pipeline

rgs2_pipeline.fit(X_train, y_train)  # Fit preprocessor + RandomForest on chronological training split

# 8. Evaluate rgs2 exclusively with MAE and R2
y_train_pred_rgs2 = rgs2_pipeline.predict(X_train)  # Predict on training split
y_test_pred_rgs2 = rgs2_pipeline.predict(X_test)  # Predict on held-out test split

train_mae_rgs2 = mean_absolute_error(y_train, y_train_pred_rgs2)  # Training MAE in minutes
train_r2_rgs2 = r2_score(y_train, y_train_pred_rgs2)  # Training R2 score
test_mae_rgs2 = mean_absolute_error(y_test, y_test_pred_rgs2)  # Held-out test MAE in minutes
test_r2_rgs2 = r2_score(y_test, y_test_pred_rgs2)  # Held-out test R2 score

print(f"rgs2 (RandomForest) | Train MAE: {train_mae_rgs2:.4f} min, Train R2: {train_r2_rgs2:.4f}")  # Print train MAE & R2
print(f"rgs2 (RandomForest) | Test  MAE: {test_mae_rgs2:.4f} min, Test  R2: {test_r2_rgs2:.4f}")  # Print test MAE & R2

# 9. Log rgs2 results to shared p3t1_rgs1_rgs2.log file
logger.info("----------------------------------------------------------")  # Visual separator for rgs2
logger.info(  # Log rgs2 metrics (MAE and R2 only) to shared log file
    "MODEL rgs2 (RandomForest, n_estimators=200, max_depth=14) | Train MAE: %.4f | Train R2: %.4f | Test MAE: %.4f | Test R2: %.4f",  # Log template
    train_mae_rgs2, train_r2_rgs2, test_mae_rgs2, test_r2_rgs2  # Log metric values
)  # End logger.info call

# 10. Save fitted rgs2 pipeline to artifacts folder
rgs2_save_path = Path("artifacts") / "rgs2_rf_pipeline.joblib"  # Path to save rgs2 pipeline
rgs2_save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure artifacts directory exists
joblib.dump(rgs2_pipeline, rgs2_save_path)  # Persist rgs2 pipeline to disk
logger.info("SAVED rgs2 pipeline to: %s", rgs2_save_path.resolve())  # Log saved artifact path


# In[3]:


# p3t1_rgs2_plot_regression  # Code block name
from pathlib import Path  # Path handling across dataset, artifacts, and project folders
import joblib  # Load saved rgs2_rf_pipeline.joblib artifact
import matplotlib.pyplot as plt  # Matplotlib for plotting regression diagnostics
import numpy as np  # NumPy for numerical operations
import pandas as pd  # Pandas for DataFrame manipulation
from sklearn.metrics import mean_absolute_error, r2_score  # Exclusive regression metrics: MAE and R2

# 1. Locate and load the dataset cleanly
search_roots = [  # Candidate directories to search for the Q1Q2 dataset
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"),  # Exact data folder path
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"),  # Exact capstone root folder
    Path("."),  # Current working directory
    Path(".."),  # Parent directory
    Path("../Instructions&Data"),  # Sibling data directory
    Path("../../Instructions&Data"),  # Two levels up data directory
]  # End search_roots list

matches = []  # Collect matching dataset files
for root in search_roots:  # Search each candidate root
    if root.exists():  # Verify directory exists
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate paths while preserving order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV files when present
data_path = csv_matches[0] if csv_matches else unique_matches[0]  # Select best matching dataset path

df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)  # Load dataset

# 2. Sort chronologically by timestamp if present (raw timestamps stay out of X)
time_col = (  # Choose timestamp column for chronological sorting
    "date_time_parsed" if "date_time_parsed" in df.columns  # Prefer parsed timestamp column
    else ("date_time" if "date_time" in df.columns else None)  # Fallback to raw date_time column
)  # End time_col selection

if time_col is not None:  # Sort rows chronologically when timestamp column exists
    df["_sort_dt"] = pd.to_datetime(df[time_col], errors="coerce")  # Convert timestamp column to datetime
    df = df.sort_values("_sort_dt").reset_index(drop=True)  # Sort ascending by time and reset index

# 3. Compute travel_time_min proxy (18.0-min baseline; congestion_4tier primary, weather minor)
alpha_traffic_map = {  # 4-tier congestion delay coefficients
    "Free-Flow": 0.00, "Free-flow": 0.00, "free-flow": 0.00, "free_flow": 0.00, 0: 0.00,  # Free-Flow (0%)
    "Moderate": 0.20,  "moderate": 0.20,  1: 0.20,  # Moderate (+20%)
    "Heavy": 0.55,     "heavy": 0.55,     2: 0.55,  # Heavy (+55%)
    "Severe": 1.10,    "severe": 1.10,    3: 0.10,  # Severe (+110%)
}  # End alpha_traffic_map

alpha_traffic_map["Severe"] = 1.10  # Ensure exact +110% severe traffic coefficient
alpha_traffic_map["severe"] = 1.10  # Ensure exact +110% lowercase severe coefficient
alpha_traffic_map[3] = 1.10  # Ensure exact +110% numeric code 3 coefficient

alpha_weather_map = {  # Low-weight weather modifiers
    "Clear": 0.00, "Clouds": 0.02, "Mist": 0.03, "Haze": 0.03, "Drizzle": 0.04,  # Light/no delay weathers
    "Fog": 0.05, "Smoke": 0.05, "Rain": 0.08, "Snow": 0.12, "Thunderstorm": 0.10, "Squall": 0.10,  # Rain/snow/storm
}  # End alpha_weather_map

alpha_traffic = df["congestion_4tier"].map(alpha_traffic_map)  # Map congestion_4tier to traffic delay weight
alpha_weather = df["weather_main"].map(alpha_weather_map).fillna(0.02) if "weather_main" in df.columns else 0.0  # Map weather_main
df["travel_time_min"] = 18.0 * (1.0 + alpha_traffic) * (1.0 + alpha_weather)  # Proxy target in minutes

# 4. Enforce strict feature guardrails and slice chronological 80/20 test set
forbidden_and_target_cols = {  # Excluded from X to prevent leakage
    "travel_time_min", "congestion_4tier", "congestion_category",  # Target and congestion columns
    "traffic_volume", "traffic_volume_01", "high_risk",  # Forbidden volume and classification columns
    "date_time", "date_time_parsed", "_sort_dt",  # Timestamp and sorting columns
}  # End forbidden_and_target_cols

feature_cols = [c for c in df.columns if c not in forbidden_and_target_cols]  # Safe features list
X = df[feature_cols].copy()  # Feature matrix X
y = df["travel_time_min"].copy()  # Target series y

split_idx = int(len(df) * 0.80)  # 80/20 chronological split boundary
X_test = X.iloc[split_idx:].copy()  # Held-out test features
y_test = y.iloc[split_idx:].copy()  # Held-out test target

# 5. Load rgs2 pipeline (from memory if defined, otherwise from saved joblib artifact)
model_path = Path("artifacts") / "rgs2_rf_pipeline.joblib"  # Saved rgs2 artifact path
loaded_rgs2 = rgs2_pipeline if "rgs2_pipeline" in globals() else joblib.load(model_path)  # Retrieve fitted rgs2 pipeline

y_test_pred_rgs2 = loaded_rgs2.predict(X_test)  # Generate rgs2 test predictions
test_mae_rgs2 = mean_absolute_error(y_test, y_test_pred_rgs2)  # Compute Test MAE in minutes
test_r2_rgs2 = r2_score(y_test, y_test_pred_rgs2)  # Compute Test R2 score

# 6. Plot 2-panel regression diagnostic graph for rgs2 (MAE and R2 only)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))  # Create side-by-side 1x2 figure

# Panel 1: Actual vs. Predicted travel_time_min with ideal 45-degree line
axes[0].scatter(y_test, y_test_pred_rgs2, alpha=0.25, s=12, color="#2ca02c", label="Test observations")  # Scatter points
min_val = min(float(y_test.min()), float(y_test_pred_rgs2.min()))  # Lower bound for diagonal line
max_val = max(float(y_test.max()), float(y_test_pred_rgs2.max()))  # Upper bound for diagonal line
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal y = x")  # Reference line
axes[0].set_title(  # Title displaying rgs2 Test MAE and Test R2
    f"rgs2 (RandomForest) Actual vs. Predicted\nTest MAE: {test_mae_rgs2:.4f} min | Test R2: {test_r2_rgs2:.4f}"  # Title text
)  # End set_title
axes[0].set_xlabel("Actual travel_time_min (min)")  # X-axis label
axes[0].set_ylabel("Predicted travel_time_min (min)")  # Y-axis label
axes[0].legend(loc="upper left")  # Show legend
axes[0].grid(True, linestyle=":", alpha=0.5)  # Subtle grid

# Panel 2: Mean residual (Actual - Predicted) by hour of day if 'hour' is in X_test
residuals_rgs2 = y_test.values - y_test_pred_rgs2  # Prediction residuals in minutes
if "hour" in X_test.columns:  # Group residuals by hour when available
    res_df = pd.DataFrame({"hour": X_test["hour"].values, "residual": residuals_rgs2})  # Build residual DataFrame
    hourly_mean_res = res_df.groupby("hour")["residual"].mean()  # Mean residual per hour
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)  # Zero-error reference line
    axes[1].plot(hourly_mean_res.index, hourly_mean_res.values, marker="o", color="#2ca02c", linewidth=2)  # Plot hourly mean residual
    axes[1].set_title("rgs2 Mean Residual (Actual - Predicted) by Hour")  # Panel 2 title
    axes[1].set_xlabel("Hour of Day")  # X-axis label
    axes[1].set_ylabel("Mean Residual (min)")  # Y-axis label
    axes[1].set_xticks(range(0, 24, 2))  # Tick every 2 hours
else:  # Fallback residual scatter against predicted values
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)  # Zero-error reference line
    axes[1].scatter(y_test_pred_rgs2, residuals_rgs2, alpha=0.25, s=12, color="#2ca02c")  # Residual scatter
    axes[1].set_title("rgs2 Residuals vs. Predicted Travel Time")  # Fallback title
    axes[1].set_xlabel("Predicted travel_time_min (min)")  # X-axis label
    axes[1].set_ylabel("Residual: Actual - Predicted (min)")  # Y-axis label
axes[1].grid(True, linestyle=":", alpha=0.5)  # Subtle grid

plt.tight_layout()  # Adjust subplot spacing cleanly
plt.show()  # Render figure in Jupyter


# In[6]:


# p3t1_rgs1_rgs2_prediction_machine_setup  # Code block name
from pathlib import Path  # Path handling across dataset and saved pipeline artifacts
import joblib  # Load saved rgs1 and rgs2 pipeline artifacts
import numpy as np  # NumPy for cyclical time features and numerical checks
import pandas as pd  # Pandas for DataFrame reference and single-row inference

# 1. Load dataset reference and safe feature columns (no leakage columns allowed)
search_roots = [  # Candidate folders to locate the Q1Q2 dataset
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"),  # Exact data path
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"),  # Capstone root path
    Path("."),  # Current working directory
    Path(".."),  # Parent directory
    Path("../Instructions&Data"),  # Sibling data directory
]  # End search_roots list

matches = []  # Collect matching dataset files
for root in search_roots:  # Search candidate directories
    if root.exists():  # Check directory exists
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate paths in order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV files if present
data_path = csv_matches[0] if csv_matches else unique_matches[0]  # Selected dataset path

df_ref = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)  # Reference data

forbidden_and_target_cols = {  # Strictly excluded from X to prevent data leakage
    "travel_time_min", "congestion_4tier", "congestion_category",  # Target and congestion columns
    "traffic_volume", "traffic_volume_01", "high_risk",  # Forbidden volume and risk columns
    "date_time", "date_time_parsed", "_sort_dt",  # Timestamp and helper columns
}  # End forbidden_and_target_cols

safe_feature_cols = [c for c in df_ref.columns if c not in forbidden_and_target_cols]  # Safe features list

# 2. Load both saved pipelines (rgs1 Ridge and rgs2 RandomForest)
rgs1_path = Path("artifacts") / "rgs1_ridge_pipeline.joblib"  # Saved rgs1 artifact path
rgs2_path = Path("artifacts") / "rgs2_rf_pipeline.joblib"  # Saved rgs2 artifact path

model_rgs1 = rgs1_pipeline if "rgs1_pipeline" in globals() else joblib.load(rgs1_path)  # Load rgs1 pipeline
model_rgs2 = rgs2_pipeline if "rgs2_pipeline" in globals() else joblib.load(rgs2_path)  # Load rgs2 pipeline

# 3. Build numeric code maps for Weather (1..N) and Day where Sunday = 1 (1..7)
weather_list = (  # Known weather labels from dataset
    sorted(df_ref["weather_main"].dropna().astype(str).unique().tolist())  # Sorted unique weather labels
    if "weather_main" in df_ref.columns  # Check column existence
    else ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]  # Fallback list
)  # End weather_list

weather_code_to_label = {idx + 1: w for idx, w in enumerate(weather_list)}  # Map 1..N -> weather label

day_code_to_info = {  # User day code mapping where Sunday = 1
    1: ("Sunday", 6, 1),     # Code 1 -> Sunday (Mon=0..Sun=6 is 6, is_weekend=1)
    2: ("Monday", 0, 0),     # Code 2 -> Monday (Mon=0..Sun=6 is 0, is_weekend=0)
    3: ("Tuesday", 1, 0),    # Code 3 -> Tuesday (Mon=0..Sun=6 is 1, is_weekend=0)
    4: ("Wednesday", 2, 0),  # Code 4 -> Wednesday (Mon=0..Sun=6 is 2, is_weekend=0)
    5: ("Thursday", 3, 0),   # Code 5 -> Thursday (Mon=0..Sun=6 is 3, is_weekend=0)
    6: ("Friday", 4, 0),     # Code 6 -> Friday (Mon=0..Sun=6 is 4, is_weekend=0)
    7: ("Saturday", 5, 1),   # Code 7 -> Saturday (Mon=0..Sun=6 is 5, is_weekend=1)
}  # End day_code_to_info

# 4. Helper to parse a strict integer within [min_val, max_val] with clear error messages
def parse_strict_int(raw_token: str, field_name: str, min_val: int, max_val: int) -> int:  # Validate bounded integer input
    token = raw_token.strip()  # Remove leading/trailing spaces
    if not token:  # Reject blank token
        raise ValueError(f"{field_name} cannot be blank (expected {min_val} to {max_val}).")  # Blank error
    num_val = float(token)  # Parse numeric string (raises ValueError if non-numeric)
    if not np.isfinite(num_val) or not num_val.is_integer():  # Reject NaN/Inf/decimals like 8.5
        raise ValueError(f"{field_name} must be a whole integer ({min_val} to {max_val}), got '{token}'.")  # Non-integer error
    int_val = int(num_val)  # Convert validated number to int
    if not (min_val <= int_val <= max_val):  # Enforce closed range bounds
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}, got {int_val}.")  # Out-of-range error
    return int_val  # Return valid integer

# 5. Helper to construct a safe 1-row feature DataFrame from numeric inputs
def build_numeric_input_row(hour_val: int, weather_code: int, day_code: int):  # Build safe 1-row input + labels
    row = {}  # Initialize row dictionary
    for col in safe_feature_cols:  # Fill all safe columns with dataset defaults first
        if pd.api.types.is_numeric_dtype(df_ref[col]):  # Numeric default = median
            med_val = df_ref[col].median()  # Compute median
            row[col] = float(med_val) if pd.notna(med_val) else 0.0  # Safe finite float
        else:  # Categorical default = mode
            mode_vals = df_ref[col].dropna().mode()  # Compute mode
            row[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else ""  # Safe string fallback

    weather_label = weather_code_to_label[weather_code]  # Resolve weather label from numeric code
    day_name, dow_mon0, weekend_flag = day_code_to_info[day_code]  # Resolve day name, Mon=0 index, and weekend flag

    if "hour" in row:  # Hour feature (0-23)
        row["hour"] = int(hour_val)  # Assign hour
    if "hour_sin" in row:  # Cyclical sine of hour
        row["hour_sin"] = float(np.sin(2.0 * np.pi * hour_val / 24.0))  # Compute hour_sin
    if "hour_cos" in row:  # Cyclical cosine of hour
        row["hour_cos"] = float(np.cos(2.0 * np.pi * hour_val / 24.0))  # Compute hour_cos
    if "day_of_week" in row:  # Day of week (Mon=0 .. Sun=6)
        row["day_of_week"] = int(dow_mon0)  # Assign converted day_of_week
    if "dow_sin" in row:  # Cyclical sine of day_of_week
        row["dow_sin"] = float(np.sin(2.0 * np.pi * dow_mon0 / 7.0))  # Compute dow_sin
    if "dow_cos" in row:  # Cyclical cosine of day_of_week
        row["dow_cos"] = float(np.cos(2.0 * np.pi * dow_mon0 / 7.0))  # Compute dow_cos
    if "is_weekend" in row:  # Weekend flag
        row["is_weekend"] = int(weekend_flag)  # Assign weekend flag

    if "weather_main" in row:  # Main weather category
        row["weather_main"] = weather_label  # Assign weather label
    if "weather_clear" in row:  # Clear flag
        row["weather_clear"] = int(weather_label == "Clear")  # Clear indicator
    if "weather_clouds" in row:  # Clouds flag
        row["weather_clouds"] = int(weather_label == "Clouds")  # Clouds indicator
    if "weather_rain" in row:  # Rain flag
        row["weather_rain"] = int(weather_label == "Rain")  # Rain indicator
    if "weather_snow" in row:  # Snow flag
        row["weather_snow"] = int(weather_label == "Snow")  # Snow indicator
    if "weather_mist" in row:  # Mist flag
        row["weather_mist"] = int(weather_label == "Mist")  # Mist indicator
    if "weather_haze" in row:  # Haze flag
        row["weather_haze"] = int(weather_label == "Haze")  # Haze indicator
    if "weather_fog" in row:  # Fog flag
        row["weather_fog"] = int(weather_label == "Fog")  # Fog indicator
    if "weather_drizzle" in row:  # Drizzle flag
        row["weather_drizzle"] = int(weather_label == "Drizzle")  # Drizzle indicator
    if "weather_thunderstorm" in row:  # Thunderstorm flag
        row["weather_thunderstorm"] = int(weather_label == "Thunderstorm")  # Thunderstorm indicator
    if "weather_squall" in row:  # Squall flag
        row["weather_squall"] = int(weather_label == "Squall")  # Squall indicator
    if "weather_smoke" in row:  # Smoke flag
        row["weather_smoke"] = int(weather_label == "Smoke")  # Smoke indicator
    if "has_rain" in row:  # Rain indicator
        row["has_rain"] = int(weather_label in {"Rain", "Drizzle", "Thunderstorm"})  # Has rain
    if "has_snow" in row:  # Snow indicator
        row["has_snow"] = int(weather_label == "Snow")  # Has snow
    if "has_precipitation" in row:  # Precipitation indicator
        row["has_precipitation"] = int(weather_label in {"Rain", "Drizzle", "Thunderstorm", "Snow"})  # Has precip
    if "is_adverse_weather" in row:  # Adverse weather indicator
        row["is_adverse_weather"] = int(weather_label not in {"Clear", "Clouds"})  # Adverse flag

    out_df = pd.DataFrame([row], columns=safe_feature_cols)  # Build 1-row DataFrame in safe column order
    num_cols = out_df.select_dtypes(include=[np.number]).columns  # Numeric columns check
    if not np.isfinite(out_df[num_cols].to_numpy(dtype=float)).all():  # Ensure finite numbers
        raise FloatingPointError("Non-finite numerical value found in input features.")  # Finite guard
    return out_df, weather_label, day_name  # Return DataFrame plus readable labels

# 6. Callable object to run a single-line prediction with both rgs1 and rgs2
class TravelTimePredictor:  # Callable prediction machine object
    def __call__(self):  # Run interactive numeric input and print both model predictions
        print("Welcome to the travel time prediction machine")  # Required welcome header
        print("12 miles I94 from St. Paul to Minneapolis")  # Required corridor subtitle
        print("-" * 52)  # Visual divider
        print("Weather codes:", ", ".join(f"{k}={v}" for k, v in weather_code_to_label.items()))  # Print weather codes
        print("Day codes (Sunday=1): 1=Sun, 2=Mon, 3=Tue, 4=Wed, 5=Thu, 6=Fri, 7=Sat")  # Print day codes
        print("-" * 52)  # Visual divider

        raw_input = input(  # Single all-numeric input prompt
            f"Enter 'hour (0-23), weather_code (1-{len(weather_code_to_label)}), day_code (1-7)' (e.g. '8, 7, 4'): "  # Prompt
        ).strip()  # Clean input string

        try:  # Validate inputs and predict with both rgs1 and rgs2
            parts = [p.strip() for p in raw_input.split(",")]  # Split comma-separated numbers
            if len(parts) != 3:  # Require all 3 numeric values
                raise ValueError("Please enter 3 numbers separated by commas: hour (0-23), weather_code, day_code (1-7).")  # Count error

            hour_num = parse_strict_int(parts[0], "Hour", 0, 23)  # Validate hour 0..23
            weather_num = parse_strict_int(parts[1], "Weather code", 1, len(weather_code_to_label))  # Validate weather 1..N
            day_num = parse_strict_int(parts[2], "Day code", 1, 7)  # Validate day 1..7 (Sunday=1)

            X_in, weather_name, day_name = build_numeric_input_row(hour_num, weather_num, day_num)  # Construct input row

            pred_rgs1 = float(model_rgs1.predict(X_in)[0])  # Predict travel_time_min with rgs1 (Ridge)
            pred_rgs2 = float(model_rgs2.predict(X_in)[0])  # Predict travel_time_min with rgs2 (RandomForest)

            if not (np.isfinite(pred_rgs1) and np.isfinite(pred_rgs2)):  # Guard against NaN/Inf predictions
                raise FloatingPointError("Prediction returned a non-finite value.")  # Output guard

            print(f"\nSelected -> Hour: {hour_num:02d}:00 | Weather: {weather_num} ({weather_name}) | Day: {day_num} ({day_name})")  # Summary
            print(f"rgs1 (Ridge)        Predicted Travel Time: {pred_rgs1:.2f} min")  # rgs1 prediction
            print(f"rgs2 (RandomForest) Predicted Travel Time: {pred_rgs2:.2f} min")  # rgs2 prediction

        except (ValueError, KeyError, TypeError, FloatingPointError) as exc:  # Friendly error handling
            print(f"\nInput Error: {exc}")  # Print clear error message without crashing

predict_travel_time = TravelTimePredictor()  # Instantiate callable predictor object


# In[7]:


predict_travel_time()


# In[ ]:




