#!/usr/bin/env python
# coding: utf-8

# In[5]:


# p3t1_rgs1_setup_and_target  # Code block name
import logging  # Standard logging module for shared rgs1/rgs2 log file
from pathlib import Path  # Path handling across project and Windows folders
import numpy as np  # NumPy for numerical operations
import pandas as pd  # Pandas for tabular data loading and manipulation

# 1. Locate dataset using exact path first, then nearby project folders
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
    if root.exists():  # Check that directory exists before searching
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate resolved paths in order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV files when available
data_path = csv_matches[0] if csv_matches else (unique_matches[0] if unique_matches else None)  # Select best match

if data_path is None:  # Raise clear error if no matching file was found
    raise FileNotFoundError("Could not find Traffic_Volume_HighRisk_Q1Q2* in expected project folders.")  # Stop on missing file

df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)  # Load dataset into DataFrame

# 2. Configure shared regression log file (p3t1_rgs1_rgs2.log) matching cls1/cls2 pattern
cls_log_candidates = [  # Check where p3t1_cls1_cls2.log lives so rgs1/rgs2 logs sit in the same spot
    Path("p3t1_cls1_cls2.log"),  # Current folder log path
    Path("../logs/p3t1_cls1_cls2.log"),  # Sibling logs folder path
    Path("logs/p3t1_cls1_cls2.log"),  # Subfolder logs path
]  # End cls_log_candidates list

existing_cls_log = next((p for p in cls_log_candidates if p.exists()), None)  # Find existing classification log if present
if existing_cls_log is not None:  # Match classification log directory if found
    log_path = existing_cls_log.parent / "p3t1_rgs1_rgs2.log"  # Shared regression log in same folder
elif Path("../logs").exists():  # Otherwise check ../logs
    log_path = Path("../logs/p3t1_rgs1_rgs2.log")  # Use ../logs folder
elif Path("logs").exists():  # Otherwise check ./logs
    log_path = Path("logs/p3t1_rgs1_rgs2.log")  # Use ./logs folder
else:  # Default to current working directory
    log_path = Path("p3t1_rgs1_rgs2.log")  # Local log file fallback

log_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure log directory exists

logger = logging.getLogger("p3t1_rgs1_rgs2")  # Create dedicated logger for rgs1 and rgs2
logger.setLevel(logging.INFO)  # Capture INFO and higher messages
logger.handlers.clear()  # Prevent duplicate handlers on cell re-run
logger.propagate = False  # Avoid duplicate output in root logger

file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")  # Append logs to shared log file
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Format file log lines
logger.addHandler(file_handler)  # Attach file handler to logger

stream_handler = logging.StreamHandler()  # Echo logs to notebook output stream
stream_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Format console log lines
logger.addHandler(stream_handler)  # Attach stream handler to logger

logger.info("==========================================================")  # Log visual section separator
logger.info("STAGE: p3t1_rgs1_setup | Dataset: %s | Shape: %s", data_path.resolve(), df.shape)  # Log dataset path and shape

# 3. Sort chronologically by timestamp if present (timestamps stay out of X)
time_col = (  # Select best available timestamp column for sorting
    "date_time_parsed" if "date_time_parsed" in df.columns  # Prefer parsed timestamp column
    else ("date_time" if "date_time" in df.columns else None)  # Fallback to raw date_time column
)  # End time_col selection

if time_col is not None:  # Sort rows chronologically when timestamp column exists
    df["_sort_dt"] = pd.to_datetime(df[time_col], errors="coerce")  # Convert timestamp column to datetime
    df = df.sort_values("_sort_dt").reset_index(drop=True)  # Sort chronologically and reset row index

# 4. Inspect unique congestion_4tier and weather_main labels
print("Unique congestion_4tier values:", df["congestion_4tier"].unique().tolist())  # Print congestion tiers
if "weather_main" in df.columns:  # Check if weather_main column exists
    print("Unique weather_main values:", df["weather_main"].dropna().unique().tolist())  # Print weather categories

# 5. Compute travel_time_min proxy (18.0-min baseline; congestion_4tier primary, weather minor)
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

alpha_traffic = df["congestion_4tier"].map(alpha_traffic_map)  # Map congestion_4tier to alpha_traffic
if alpha_traffic.isna().any():  # Fail fast if any congestion_4tier value was not mapped
    unmapped_t = df.loc[alpha_traffic.isna(), "congestion_4tier"].unique().tolist()  # Collect unmapped values
    raise ValueError(f"Unmapped congestion_4tier values found: {unmapped_t}")  # Raise descriptive error

if "weather_main" in df.columns:  # Map weather_main if available
    alpha_weather = df["weather_main"].map(alpha_weather_map).fillna(0.02)  # Default unknown weather to minor +2%
else:  # Fallback if weather_main is absent
    alpha_weather = pd.Series(0.0, index=df.index)  # Zero weather modifier fallback

BASELINE_MIN = 18.0  # Corridor baseline travel time (minutes) under clear traffic + clear weather
df["travel_time_min"] = BASELINE_MIN * (1.0 + alpha_traffic) * (1.0 + alpha_weather)  # Compute proxy target

summary = df["travel_time_min"].describe()  # Compute summary statistics for travel_time_min
logger.info(  # Log target summary statistics to shared log file
    "TARGET travel_time_min | Baseline: %.1f min | Mean: %.3f | Std: %.3f | Min: %.3f | Median: %.3f | Max: %.3f",  # Log template
    BASELINE_MIN, summary["mean"], summary["std"], summary["min"], summary["50%"], summary["max"]  # Log values
)  # End logger.info call

# 6. Enforce strict feature guardrails (exclude target, proxy sources, timestamps, and forbidden cols)
forbidden_and_target_cols = {  # Columns strictly forbidden in feature matrix X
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

feature_cols = [c for c in df.columns if c not in forbidden_and_target_cols]  # Build safe feature list
logger.info("SAFE FEATURES (%d): %s", len(feature_cols), feature_cols)  # Log count and names of safe features
logger.info("SHARED LOG PATH: %s", log_path.resolve())  # Log resolved shared log file location


# In[6]:


# p3t1_rgs1_split_and_ridge  # Code block name
import logging  # Standard logging module for shared rgs1/rgs2 log file
from pathlib import Path  # Path handling for saving model and checking log location
import joblib  # Serialize fitted pipeline for later reuse / interactive input box
import numpy as np  # NumPy for numerical checks
import pandas as pd  # Pandas for DataFrame slicing and feature inspection
from sklearn.compose import ColumnTransformer  # Apply distinct preprocessing to numeric and categorical features
from sklearn.impute import SimpleImputer  # Impute missing values cleanly inside pipeline
from sklearn.linear_model import Ridge  # Regularized linear regression baseline (rgs1)
from sklearn.metrics import mean_absolute_error, r2_score  # Exclusive regression metrics: MAE and R2
from sklearn.pipeline import Pipeline  # Bundle preprocessing and regressor to prevent leakage
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Encode categoricals and scale numeric features

# 1. Reuse existing shared logger (or re-attach cleanly if kernel restarted)
logger = logging.getLogger("p3t1_rgs1_rgs2")  # Retrieve shared regression logger
if not logger.handlers:  # Re-initialize handlers only if logger has none
    log_path = Path(r"C:\Users\ASUS\NUSNotebooks\M33_CapstoneProject\logs\p3t1_rgs1_rgs2.log")  # Shared log path
    log_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure logs directory exists
    logger.setLevel(logging.INFO)  # Set logging level to INFO
    logger.propagate = False  # Prevent duplicate logging to root logger
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")  # Append to shared log file
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Set log line format
    sh = logging.StreamHandler()  # Stream output to notebook console
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))  # Set console log format
    logger.addHandler(fh)  # Attach file handler
    logger.addHandler(sh)  # Attach stream handler

# 2. Verify feature guardrails before splitting
forbidden_and_target_cols = {  # Strictly forbidden columns in feature matrix X
    "travel_time_min",  # Regression target
    "congestion_4tier",  # Proxy source column
    "congestion_category",  # Forbidden congestion column
    "traffic_volume",  # Forbidden volume column
    "traffic_volume_01",  # Forbidden normalized volume column
    "high_risk",  # Forbidden binary target
    "date_time",  # Raw timestamp column
    "date_time_parsed",  # Parsed timestamp column
    "_sort_dt",  # Internal sorting helper column
}  # End forbidden_and_target_cols

active_features = [c for c in feature_cols if c not in forbidden_and_target_cols]  # Double-check safe feature list
assert len(set(active_features).intersection(forbidden_and_target_cols)) == 0, "Leakage guardrail violated!"  # Assert zero leakage

X = df[active_features].copy()  # Build feature DataFrame X from safe features only
y = df["travel_time_min"].copy()  # Build target Series y

# 3. Execute chronological 80/20 split (df was already sorted chronologically in step 3)
split_idx = int(len(df) * 0.80)  # Compute 80% chronological index cutoff
X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()  # Slice earlier 80% train and later 20% test
y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()  # Slice corresponding target values

logger.info(  # Log split sizes and target means
    "SPLIT chronological_80_20 | Train rows: %d | Test rows: %d | Train y mean: %.3f | Test y mean: %.3f",  # Log template
    len(X_train), len(X_test), y_train.mean(), y_test.mean()  # Log split statistics
)  # End logger.info call

# 4. Build preprocessing pipeline (fit strictly on X_train inside Pipeline)
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()  # Identify numeric feature columns
cat_cols = [c for c in X_train.columns if c not in num_cols]  # Identify categorical/object/bool feature columns

num_transformer = Pipeline(steps=[  # Numeric preprocessing steps
    ("imputer", SimpleImputer(strategy="median")),  # Median imputation for numeric missing values
    ("scaler", StandardScaler()),  # Standardize numeric features for Ridge regression
])  # End num_transformer

cat_transformer = Pipeline(steps=[  # Categorical preprocessing steps
    ("imputer", SimpleImputer(strategy="most_frequent")),  # Most-frequent imputation for categorical missing values
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),  # One-hot encode unseen categories safely
])  # End cat_transformer

preprocessor = ColumnTransformer(  # Combine numeric and categorical transformers
    transformers=[  # List of column transformers
        ("num", num_transformer, num_cols),  # Apply numeric pipeline to numeric columns
        ("cat", cat_transformer, cat_cols),  # Apply categorical pipeline to categorical columns
    ],  # End transformers list
    remainder="drop",  # Drop any unlisted columns safely
)  # End preprocessor

# 5. Train rgs1 (Ridge regression baseline) and evaluate exclusively with MAE and R2
rgs1_pipeline = Pipeline(steps=[  # End-to-end rgs1 pipeline
    ("preprocessor", preprocessor),  # Fit preprocessing only on training fold during .fit()
    ("model", Ridge(alpha=10.0, random_state=42)),  # Regularized linear regression baseline
])  # End rgs1_pipeline

rgs1_pipeline.fit(X_train, y_train)  # Fit preprocessor + Ridge on chronological training split

y_train_pred = rgs1_pipeline.predict(X_train)  # Predict on training set to check fit/overfitting
y_test_pred = rgs1_pipeline.predict(X_test)  # Predict on held-out chronological test set

train_mae = mean_absolute_error(y_train, y_train_pred)  # Training MAE in minutes
train_r2 = r2_score(y_train, y_train_pred)  # Training R2 score
test_mae = mean_absolute_error(y_test, y_test_pred)  # Held-out test MAE in minutes
test_r2 = r2_score(y_test, y_test_pred)  # Held-out test R2 score

print(f"rgs1 (Ridge) | Train MAE: {train_mae:.4f} min, Train R2: {train_r2:.4f}")  # Print train MAE and R2
print(f"rgs1 (Ridge) | Test  MAE: {test_mae:.4f} min, Test  R2: {test_r2:.4f}")  # Print test MAE and R2

logger.info(  # Log rgs1 evaluation metrics (MAE and R2 only) to shared log file
    "MODEL rgs1 (Ridge, alpha=10.0) | Train MAE: %.4f | Train R2: %.4f | Test MAE: %.4f | Test R2: %.4f",  # Log template
    train_mae, train_r2, test_mae, test_r2  # Log metric values
)  # End logger.info call

# 6. Save fitted rgs1 pipeline for later comparison and interactive inference input box
model_save_path = Path("artifacts") / "rgs1_ridge_pipeline.joblib"  # Artifact output path
model_save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure artifacts folder exists
joblib.dump(rgs1_pipeline, model_save_path)  # Persist fitted pipeline to disk
logger.info("SAVED rgs1 pipeline to: %s", model_save_path.resolve())  # Log saved artifact path


# In[7]:


# p3t1_rgs1_plot_regression  # Code block name
from pathlib import Path  # Path handling across project, data, and saved model folders
import joblib  # Load saved rgs1_ridge_pipeline.joblib artifact
import matplotlib.pyplot as plt  # Matplotlib for plotting regression diagnostics
import numpy as np  # NumPy for numerical operations
import pandas as pd  # Pandas for DataFrame manipulation
from sklearn.metrics import mean_absolute_error, r2_score  # Exclusive regression metrics: MAE and R2

# 1. Load dataset and recreate chronological 80/20 split identically to rgs1 setup
search_roots = [  # Candidate directories to locate the Q1Q2 dataset
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"),  # Exact data directory
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"),  # Capstone root directory
    Path("."),  # Current working directory
    Path(".."),  # Parent directory
    Path("../Instructions&Data"),  # Sibling data directory
]  # End search_roots list

matches = []  # Collect matching dataset files
for root in search_roots:  # Search each candidate root
    if root.exists():  # Verify folder exists
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate paths while keeping order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV if present
data_path = csv_matches[0] if csv_matches else unique_matches[0]  # Select dataset path

df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)  # Load dataset

time_col = (  # Choose timestamp column for chronological sorting
    "date_time_parsed" if "date_time_parsed" in df.columns  # Prefer parsed timestamp
    else ("date_time" if "date_time" in df.columns else None)  # Fallback to raw timestamp
)  # End time_col selection

if time_col is not None:  # Sort chronologically when timestamp column exists
    df["_sort_dt"] = pd.to_datetime(df[time_col], errors="coerce")  # Parse timestamps
    df = df.sort_values("_sort_dt").reset_index(drop=True)  # Sort ascending by time

# 2. Recompute proxy travel_time_min (18.0-min baseline; congestion_4tier primary, weather minor)
alpha_traffic_map = {  # 4-tier congestion delay weights
    "Free-Flow": 0.00, "Free-flow": 0.00, "free-flow": 0.00, "free_flow": 0.00, 0: 0.00,  # Free-Flow (0%)
    "Moderate": 0.20,  "moderate": 0.20,  1: 0.20,  # Moderate (+20%)
    "Heavy": 0.55,     "heavy": 0.55,     2: 0.55,  # Heavy (+55%)
    "Severe": 1.10,    "severe": 1.10,    3: 1.10,  # Severe (+110%)
}  # End alpha_traffic_map

alpha_weather_map = {  # Low-weight weather modifiers
    "Clear": 0.00, "Clouds": 0.02, "Mist": 0.03, "Haze": 0.03, "Drizzle": 0.04,  # Light/no delay weathers
    "Fog": 0.05, "Smoke": 0.05, "Rain": 0.08, "Snow": 0.12, "Thunderstorm": 0.10, "Squall": 0.10,  # Rain/snow/storm
}  # End alpha_weather_map

alpha_traffic = df["congestion_4tier"].map(alpha_traffic_map)  # Map congestion_4tier
alpha_weather = df["weather_main"].map(alpha_weather_map).fillna(0.02) if "weather_main" in df.columns else 0.0  # Map weather_main
df["travel_time_min"] = 18.0 * (1.0 + alpha_traffic) * (1.0 + alpha_weather)  # Proxy target in minutes

# 3. Enforce strict feature guardrails and slice chronological 80/20 test set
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

# 4. Load rgs1 pipeline (from memory if defined, otherwise from saved joblib artifact)
model_path = Path("artifacts") / "rgs1_ridge_pipeline.joblib"  # Saved rgs1 artifact path
loaded_rgs1 = rgs1_pipeline if "rgs1_pipeline" in globals() else joblib.load(model_path)  # Retrieve fitted rgs1 pipeline

y_test_pred = loaded_rgs1.predict(X_test)  # Generate test predictions
test_mae = mean_absolute_error(y_test, y_test_pred)  # Compute Test MAE in minutes
test_r2 = r2_score(y_test, y_test_pred)  # Compute Test R2 score

# 5. Plot 2-panel regression diagnostic graph for rgs1 (MAE and R2 only)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))  # Create side-by-side 1x2 figure

# Panel 1: Actual vs. Predicted travel_time_min with ideal 45-degree line
axes[0].scatter(y_test, y_test_pred, alpha=0.25, s=12, color="#1f77b4", label="Test observations")  # Scatter points
min_val = min(float(y_test.min()), float(y_test_pred.min()))  # Lower bound for diagonal line
max_val = max(float(y_test.max()), float(y_test_pred.max()))  # Upper bound for diagonal line
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal y = x")  # Reference line
axes[0].set_title(f"rgs1 (Ridge) Actual vs. Predicted\nTest MAE: {test_mae:.4f} min | Test R2: {test_r2:.4f}")  # Title with MAE & R2
axes[0].set_xlabel("Actual travel_time_min (min)")  # X-axis label
axes[0].set_ylabel("Predicted travel_time_min (min)")  # Y-axis label
axes[0].legend(loc="upper left")  # Show legend
axes[0].grid(True, linestyle=":", alpha=0.5)  # Subtle grid

# Panel 2: Residual error (Actual - Predicted) by hour of day if 'hour' is in X_test
residuals = y_test.values - y_test_pred  # Prediction residuals in minutes
if "hour" in X_test.columns:  # Group residuals by hour when available
    res_df = pd.DataFrame({"hour": X_test["hour"].values, "residual": residuals})  # Build residual DataFrame
    hourly_mean_res = res_df.groupby("hour")["residual"].mean()  # Mean residual per hour
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)  # Zero-error reference line
    axes[1].plot(hourly_mean_res.index, hourly_mean_res.values, marker="o", color="#ff7f0e", linewidth=2)  # Plot hourly mean residual
    axes[1].set_title("rgs1 Mean Residual (Actual - Predicted) by Hour")  # Panel 2 title
    axes[1].set_xlabel("Hour of Day")  # X-axis label
    axes[1].set_ylabel("Mean Residual (min)")  # Y-axis label
    axes[1].set_xticks(range(0, 24, 2))  # Tick every 2 hours
else:  # Fallback residual scatter against predicted values
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)  # Zero-error reference line
    axes[1].scatter(y_test_pred, residuals, alpha=0.25, s=12, color="#ff7f0e")  # Residual scatter
    axes[1].set_title("rgs1 Residuals vs. Predicted Travel Time")  # Fallback title
    axes[1].set_xlabel("Predicted travel_time_min (min)")  # X-axis label
    axes[1].set_ylabel("Residual: Actual - Predicted (min)")  # Y-axis label
axes[1].grid(True, linestyle=":", alpha=0.5)  # Subtle grid

plt.tight_layout()  # Adjust subplot spacing cleanly
plt.show()  # Render figure in Jupyter


# In[ ]:




