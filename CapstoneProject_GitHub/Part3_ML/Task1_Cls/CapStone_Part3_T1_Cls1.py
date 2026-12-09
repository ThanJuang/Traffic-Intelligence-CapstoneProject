#!/usr/bin/env python
# coding: utf-8

# In[1]:


# cls1_load_v2
from datetime import datetime  # Import datetime to timestamp the log file name
from pathlib import Path  # Import Path for cross-platform file and folder paths
import logging  # Import logging for structured console and file log output
import numpy as np  # Import numpy for numerical operations
import pandas as pd  # Import pandas for tabular dataset loading and manipulation

logger = logging.getLogger("cls1_model")  # Create or retrieve a named logger for Model 1
logger.setLevel(logging.INFO)  # Set minimum log severity to INFO so status messages are recorded
logger.propagate = False  # Prevent duplicate log messages from bubbling up to root handlers

formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")  # Define consistent log line format

if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):  # Check if console handler is already attached
    ch = logging.StreamHandler()  # Create a console stream handler to print logs in Jupyter output
    ch.setLevel(logging.INFO)  # Set console handler level to INFO
    ch.setFormatter(formatter)  # Apply the shared log format to the console handler
    logger.addHandler(ch)  # Attach the console handler to the logger

candidate_log_dirs = [  # List possible locations for the shared logs directory
    Path("../../logs"),  # Top-level logs folder relative to capstone_part3
    Path("../logs"),  # One level up logs folder fallback
    Path("logs"),  # Local logs folder inside current working directory
]
log_dir = next((d for d in candidate_log_dirs if d.exists() and d.is_dir()), Path("logs"))  # Pick first existing logs directory or default to ./logs
log_dir.mkdir(parents=True, exist_ok=True)  # Create the logs folder if it does not exist yet

run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # Generate a unique timestamp string for this run
cls1_log_file = log_dir / f"cls1_high_risk_{run_timestamp}.log"  # Build the full path for the Model 1 log file

if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == cls1_log_file.resolve() for h in logger.handlers):  # Avoid attaching duplicate file handlers on re-run
    fh = logging.FileHandler(cls1_log_file, encoding="utf-8")  # Create file handler writing UTF-8 text to disk
    fh.setLevel(logging.INFO)  # Set file handler level to INFO
    fh.setFormatter(formatter)  # Apply the shared log format to the file handler
    logger.addHandler(fh)  # Attach the file handler so all logger calls save to the .log file

logger.info("Initialized Cls1 run log at: %s", cls1_log_file.resolve())  # Log the resolved path of the active log file

candidate_proxy_files = [  # List candidate paths for the saved Q1Q2 proxy dataset
    Path.home() / "Desktop" / "ML-AI" / "Module33_CapstoneProject" / "Instructions&Data" / "Traffic_Volume_HighRisk_Q1Q2.csv",  # Primary Instructions&Data path on Desktop
    Path("../../Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Relative path two levels up
    Path("../Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Relative path one level up
    Path("Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Relative path from current directory
    Path("Traffic_Volume_HighRisk_Q1Q2.csv"),  # Direct filename in current directory fallback
]

proxy_path = next((p for p in candidate_proxy_files if p.exists()), None)  # Select the first existing proxy dataset path, or None if missing
if proxy_path is None:  # Check whether the dataset was found
    logger.error("Could not find Traffic_Volume_HighRisk_Q1Q2.csv in expected locations.")  # Log an error if missing
    raise FileNotFoundError("Traffic_Volume_HighRisk_Q1Q2.csv not found.")  # Stop execution with a clear FileNotFoundError

df = pd.read_csv(proxy_path)  # Load the Q1Q2 proxy CSV into a pandas DataFrame
logger.info("Loaded proxy dataset from: %s", proxy_path.resolve())  # Log where the dataset was loaded from
logger.info("Dataset shape: %d rows x %d columns", len(df), df.shape[1])  # Log row count and column count

if "high_risk" not in df.columns:  # Verify that the target column high_risk exists
    logger.error("Missing required target column 'high_risk'.")  # Log an error if target column is absent
    raise KeyError("Column 'high_risk' not found in dataset.")  # Stop execution if target column is missing

if "date_time" in df.columns:  # Check if date_time column is present for chronological ordering
    df["date_time_parsed"] = pd.to_datetime(df["date_time"], errors="coerce")  # Parse date_time strings into datetime objects
    n_nat = int(df["date_time_parsed"].isna().sum())  # Count how many timestamps failed to parse
    if n_nat > 0:  # Warn if any timestamps became NaT
        logger.warning("Found %d unparsed date_time rows; check before chronological split.", n_nat)  # Log warning with unparsed row count
    df = df.sort_values("date_time_parsed", kind="mergesort").reset_index(drop=True)  # Sort rows chronologically and reset index cleanly
    logger.info(  # Log the start and end timestamps of the sorted dataset
        "Sorted chronologically by date_time (%s to %s).",  # Format string for min and max timestamps
        df["date_time_parsed"].min(),  # Earliest timestamp in dataset
        df["date_time_parsed"].max(),  # Latest timestamp in dataset
    )

pos_count = int((df["high_risk"] == 1).sum())  # Count positive (high_risk == 1) rows
neg_count = int((df["high_risk"] == 0).sum())  # Count negative (high_risk == 0) rows
logger.info(  # Log class counts and percentages for high_risk
    "Target high_risk distribution -> 1: %d (%.2f%%) | 0: %d (%.2f%%)",  # Format string for positive and negative counts/shares
    pos_count,  # Number of positive rows
    100.0 * pos_count / len(df),  # Percentage of positive rows
    neg_count,  # Number of negative rows
    100.0 * neg_count / len(df),  # Percentage of negative rows
)

LEAKAGE_COLS = [  # Define columns that must never be used as model features X
    "traffic_volume",  # Raw traffic volume (leaks congestion side of proxy)
    "traffic_volume_01",  # Scaled traffic volume (leaks congestion side of proxy)
    "congestion_4tier",  # 4-tier congestion label (leaks congestion side of proxy)
    "congestion_category",  # Quartile congestion label (leaks congestion side of proxy)
    "high_risk",  # Target label itself
    "date_time",  # Raw timestamp string
    "date_time_parsed",  # Parsed timestamp helper column
]
present_leak_cols = [c for c in LEAKAGE_COLS if c in df.columns]  # Filter to guardrail columns actually present in df
logger.info("Guardrail reference columns present in dataframe (must stay out of X): %s", present_leak_cols)  # Log excluded columns for auditability


# In[2]:


# cls1_inspect
logger.info("=== Dataset Inspection Started ===")  # Log start of dataset inspection step

logger.info("Column names and dtypes:")  # Log header for column list and data types
for col, dtype in df.dtypes.items():  # Iterate through each column and its pandas dtype
    logger.info("  - %s : %s", col, dtype)  # Log column name and dtype

missing_series = df.isna().sum()  # Count missing values per column
missing_cols = missing_series[missing_series > 0]  # Filter to columns that have at least one missing value
if len(missing_cols) == 0:  # Check if the entire dataset has zero missing values
    logger.info("Missing values check: 0 missing values across all %d columns.", df.shape[1])  # Log clean missingness result
else:  # Handle case where some columns contain missing values
    logger.warning("Columns with missing values (%d):", len(missing_cols))  # Log count of columns with missing values
    for col, cnt in missing_cols.items():  # Iterate through columns with missing values
        logger.warning("  - %s : %d missing (%.2f%%)", col, int(cnt), 100.0 * cnt / len(df))  # Log count and percentage missing

if "congestion_category" in df.columns:  # Check if congestion_category exists for cross-tab inspection
    ct = pd.crosstab(df["congestion_category"], df["high_risk"], margins=True)  # Build cross-tab of congestion vs high_risk
    logger.info("Cross-tab congestion_category vs high_risk:\n%s", ct.to_string())  # Log formatted cross-tab table

if "weather_main" in df.columns:  # Check if weather_main exists for weather risk inspection
    w_ct = pd.crosstab(df["weather_main"], df["high_risk"], margins=True)  # Build cross-tab of weather_main vs high_risk
    logger.info("Cross-tab weather_main vs high_risk:\n%s", w_ct.to_string())  # Log formatted weather cross-tab table

logger.info("=== Dataset Inspection Completed ===")  # Log completion of inspection step


# In[3]:


# cls1_train_lr
from sklearn.compose import ColumnTransformer  # Import ColumnTransformer to apply different preprocessing per column type
from sklearn.impute import SimpleImputer  # Import SimpleImputer to handle any missing values safely
from sklearn.linear_model import LogisticRegression  # Import LogisticRegression as our baseline classifier
from sklearn.metrics import (  # Import evaluation metrics for classification performance
    accuracy_score,  # Overall accuracy metric
    classification_report,  # Precision, recall, and F1 summary per class
    confusion_matrix,  # Confusion matrix array
    f1_score,  # F1 score for positive class high_risk
    precision_score,  # Precision score for positive class high_risk
    recall_score,  # Recall score for positive class high_risk
    roc_auc_score,  # ROC-AUC score using predicted probabilities
)
from sklearn.model_selection import TimeSeriesSplit  # Import TimeSeriesSplit for chronological validation awareness
from sklearn.pipeline import Pipeline  # Import Pipeline to chain preprocessing and classifier without leakage
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Import encoders and scalers for features

logger.info("=== Model 1 (Logistic Regression) Feature & Split Setup Started ===")  # Log start of model setup

TARGET_COL = "high_risk"  # Target column name in proxy dataset

STRICT_FORBIDDEN_COLS = {  # Columns that would leak congestion or target definition
    "traffic_volume",  # Raw traffic volume
    "traffic_volume_01",  # Scaled traffic volume
    "congestion_4tier",  # 4-tier congestion category
    "congestion_category",  # Quartile congestion category
    "high_risk",  # Target column itself
    "date_time",  # Raw timestamp column
    "date_time_parsed",  # Parsed timestamp helper column
}

# Build feature list from all non-forbidden columns (Alt 1 context excluding leakage/IDs)
candidate_features = [c for c in df.columns if c not in STRICT_FORBIDDEN_COLS]  # Select safe predictor columns

# Verify zero forbidden columns slipped into feature set
overlap_forbidden = set(candidate_features).intersection(STRICT_FORBIDDEN_COLS)  # Check intersection with forbidden set
if overlap_forbidden:  # Guard against accidental leakage
    logger.error("Leakage check failed! Forbidden columns in X: %s", overlap_forbidden)  # Log error if leakage found
    raise ValueError(f"Forbidden columns detected in features: {overlap_forbidden}")  # Stop execution on leakage

logger.info("Selected %d non-leaking features for Model 1: %s", len(candidate_features), candidate_features)  # Log selected features

X = df[candidate_features].copy()  # Create feature DataFrame X
y = df[TARGET_COL].astype(int).copy()  # Create integer target Series y

# Chronological 80/20 split (no random shuffle to respect time order)
split_idx = int(len(df) * 0.80)  # Compute index for 80% train / 20% test chronological split
X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()  # Slice feature matrices chronologically
y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()  # Slice target vectors chronologically

logger.info("Chronological split -> Train rows: %d (%.2f%% pos) | Test rows: %d (%.2f%% pos)", len(X_train), 100.0 * y_train.mean(), len(X_test), 100.0 * y_test.mean())  # Log train/test sizes and positive rates

numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()  # Identify numeric predictor columns
categorical_cols = [c for c in X_train.columns if c not in numeric_cols]  # Identify categorical/object/bool predictor columns

logger.info("Numeric features (%d): %s", len(numeric_cols), numeric_cols)  # Log numeric columns
logger.info("Categorical features (%d): %s", len(categorical_cols), categorical_cols)  # Log categorical columns

numeric_transformer = Pipeline(steps=[  # Preprocessing pipeline for numeric columns
    ("imputer", SimpleImputer(strategy="median")),  # Fill any missing numeric values with training median
    ("scaler", StandardScaler()),  # Standardize numeric features to mean 0 and variance 1
])

categorical_transformer = Pipeline(steps=[  # Preprocessing pipeline for categorical columns
    ("imputer", SimpleImputer(strategy="most_frequent")),  # Fill missing categorical values (e.g., holiday) with mode
    ("onehot", OneHotEncoder(handle_unknown="ignore")),  # One-hot encode categories safely for unseen test categories
])

preprocessor = ColumnTransformer(transformers=[  # Combine numeric and categorical transformers
    ("num", numeric_transformer, numeric_cols),  # Apply numeric pipeline to numeric columns
    ("cat", categorical_transformer, categorical_cols),  # Apply categorical pipeline to categorical columns
])

clf1_pipeline = Pipeline(steps=[  # Full end-to-end Model 1 pipeline
    ("preprocessor", preprocessor),  # Fit preprocessing strictly on X_train
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),  # Logistic regression with class balancing
])

logger.info("Fitting Logistic Regression baseline model...")  # Log start of model training
clf1_pipeline.fit(X_train, y_train)  # Fit preprocessor and classifier on training set only
logger.info("Model 1 training completed.")  # Log completion of model training

y_pred = clf1_pipeline.predict(X_test)  # Predict binary high_risk classes on held-out test set
y_proba = clf1_pipeline.predict_proba(X_test)[:, 1]  # Predict probability of high_risk == 1 on test set

acc = accuracy_score(y_test, y_pred)  # Compute test accuracy
prec = precision_score(y_test, y_pred, zero_division=0)  # Compute test precision for class 1
rec = recall_score(y_test, y_pred, zero_division=0)  # Compute test recall for class 1
f1 = f1_score(y_test, y_pred, zero_division=0)  # Compute test F1 score for class 1
roc_auc = roc_auc_score(y_test, y_proba)  # Compute test ROC-AUC score
cm = confusion_matrix(y_test, y_pred)  # Compute confusion matrix on test set

logger.info("=== Model 1 (Logistic Regression) Test Evaluation ===")  # Log evaluation header
logger.info("Accuracy : %.4f", acc)  # Log accuracy score
logger.info("Precision: %.4f", prec)  # Log precision score
logger.info("Recall   : %.4f", rec)  # Log recall score
logger.info("F1-Score : %.4f", f1)  # Log F1 score
logger.info("ROC-AUC  : %.4f", roc_auc)  # Log ROC-AUC score
logger.info("Confusion Matrix:\n%s", cm)  # Log confusion matrix
logger.info("Classification Report:\n%s", classification_report(y_test, y_pred, digits=4, zero_division=0))  # Log full per-class report
logger.info("All Model 1 logs persisted to: %s", cls1_log_file.resolve())  # Confirm log file location


# In[4]:


# cls1_metrics
from sklearn.metrics import (  # Import the four headline classification metrics plus ROC-AUC probability scoring
    accuracy_score,  # Overall proportion of correct predictions
    f1_score,  # Harmonic mean of precision and recall for high_risk == 1
    precision_score,  # Proportion of predicted high_risk == 1 that are actually positive
    roc_auc_score,  # Area under the ROC curve using predicted probabilities for class 1
)

y_pred = clf1_pipeline.predict(X_test)  # Generate class predictions (0 or 1) on the chronological test set
y_proba = clf1_pipeline.predict_proba(X_test)[:, 1]  # Extract predicted probabilities for the positive class (high_risk == 1)

acc = accuracy_score(y_test, y_pred)  # Compute test Accuracy
prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)  # Compute test Precision for high_risk == 1
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)  # Compute test F1 score for high_risk == 1
roc_auc = roc_auc_score(y_test, y_proba)  # Compute test ROC-AUC from positive-class probabilities

metrics_summary = {  # Store the four chosen metrics in a clean dictionary
    "Accuracy": round(float(acc), 4),  # Rounded Accuracy score
    "Precision": round(float(prec), 4),  # Rounded Precision score
    "F1": round(float(f1), 4),  # Rounded F1 score
    "ROC_AUC": round(float(roc_auc), 4),  # Rounded ROC-AUC score
}

logger.info("=== Headline Metrics (Accuracy, Precision, F1, ROC-AUC) ===")  # Log section header to console and .log file
for metric_name, metric_val in metrics_summary.items():  # Loop through each of the four metrics
    logger.info("  %s : %.4f", metric_name, metric_val)  # Log each metric value clearly to the persistent log file
logger.info("Log file updated at: %s", cls1_log_file.resolve())  # Confirm where the logged metrics are saved

pd.DataFrame([metrics_summary])  # Display a compact single-row table of the four metrics in Jupyter


# In[5]:


# cls1_hyperparams
import matplotlib.pyplot as plt  # Import matplotlib to visualize numeric/key hyperparameters cleanly
import pandas as pd  # Import pandas to organize parameters into a readable table

logger.info("=== Inspecting & Visualizing Model 1 Hyperparameters ===")  # Log start of hyperparameter inspection

raw_params = clf1_pipeline.get_params(deep=True)  # Extract all nested parameters from pipeline, preprocessor, and model

params_df = pd.DataFrame(  # Convert parameter dictionary into a structured DataFrame
    [
        {
            "parameter": k,  # Full double-underscore parameter path (e.g., classifier__C)
            "component": k.split("__")[0] if "__" in k else "pipeline",  # Top-level step name
            "value": repr(v),  # String representation safe for non-scalar values
            "is_numeric": isinstance(v, (int, float)) and not isinstance(v, bool),  # Flag numeric settings
            "numeric_val": float(v) if (isinstance(v, (int, float)) and not isinstance(v, bool)) else None,  # Numeric value for plotting
        }
        for k, v in sorted(raw_params.items())  # Sort parameters alphabetically for easy scanning
    ]
)

# Log all classifier-specific hyperparameters to the persistent .log file
clf_params_df = params_df[params_df["parameter"].str.startswith("classifier__")]  # Filter to LogisticRegression parameters
logger.info("Classifier hyperparameters (%d total):\n%s", len(clf_params_df), clf_params_df[["parameter", "value"]].to_string(index=False))  # Log model parameters

# Log all pipeline/preprocessor parameters as well for full reproducibility
logger.info("Full pipeline & preprocessor parameters (%d total):\n%s", len(params_df), params_df[["parameter", "value"]].to_string(index=False))  # Log all pipeline params

# Visualize numeric hyperparameters (e.g., max_iter, C) on a log-scale horizontal bar chart
plot_df = params_df[params_df["is_numeric"] & (params_df["numeric_val"] > 0)].copy()  # Filter to positive numeric hyperparameters

if not plot_df.empty:  # Check that there are positive numeric parameters to plot
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(plot_df))))  # Create figure sized to parameter count
    ax.barh(plot_df["parameter"], plot_df["numeric_val"])  # Plot horizontal bars for numeric parameter values
    ax.set_xscale("log")  # Use log scale since values like max_iter=1000 vs C=1.0 span orders of magnitude
    ax.set_xlabel("Parameter Value (log scale)")  # Label x-axis
    ax.set_title("Model 1 Numeric Hyperparameters (clf1_pipeline)")  # Add chart title
    ax.grid(axis="x", linestyle="--", alpha=0.5)  # Add subtle vertical gridlines
    plt.tight_layout()  # Adjust spacing so labels do not clip
    plt.show()  # Render plot in Jupyter notebook

# Display a clean table of classifier hyperparameters right in the notebook cell
clf_params_df[["parameter", "value"]].reset_index(drop=True)  # Show classifier hyperparameter table


# In[6]:


# cls1_roc_curve
from sklearn.metrics import roc_auc_score, roc_curve  # Import ROC curve and ROC-AUC metric functions
import matplotlib.pyplot as plt  # Import matplotlib to render the ROC curve figure

logger.info("=== Plotting Model 1 ROC Curve ===")  # Log start of ROC curve plotting step

y_proba = clf1_pipeline.predict_proba(X_test)[:, 1]  # Predict positive-class (high_risk == 1) probabilities on X_test
fpr, tpr, thresholds = roc_curve(y_test, y_proba)  # Compute False Positive Rate, True Positive Rate, and thresholds
roc_auc = roc_auc_score(y_test, y_proba)  # Compute overall ROC-AUC score on the test set

logger.info("Test ROC-AUC: %.4f (computed across %d test samples)", roc_auc, len(y_test))  # Log ROC-AUC to console and .log file

fig, ax = plt.subplots(figsize=(7, 6))  # Create a square-ish figure for clear ROC curve aspect ratio
ax.plot(fpr, tpr, linewidth=2.2, label=f"Logistic Regression (AUC = {roc_auc:.4f})")  # Plot ROC curve with AUC in legend
ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="gray", label="Random Classifier (AUC = 0.5000)")  # Plot diagonal baseline
ax.set_xlim([0.0, 1.0])  # Set x-axis bounds from 0 to 1
ax.set_ylim([0.0, 1.05])  # Set y-axis bounds slightly above 1 for visual breathing room
ax.set_xlabel("False Positive Rate (1 - Specificity)")  # Label horizontal axis
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")  # Label vertical axis
ax.set_title("Model 1 ROC Curve — Accident Risk Proxy (Q1Q2)")  # Add descriptive chart title
ax.legend(loc="lower right")  # Place legend in lower-right corner
ax.grid(True, linestyle=":", alpha=0.6)  # Add light gridlines for readability
plt.tight_layout()  # Adjust layout to avoid clipping labels
plt.show()  # Display ROC curve in Jupyter notebook

logger.info("ROC curve plotted and logged to: %s", cls1_log_file.resolve())  # Confirm log file remains updated


# In[7]:


# p3t1_shared_log
from pathlib import Path  # Import Path for cross-platform folder and file handling
import logging  # Import logging to write persistent combined run logs

SHARED_LOG_FILENAME = "p3t1_cls1_cls2.log"  # Shared log file name used by both p3t1cls1 and p3t1cls2

def get_shared_logger(logger_name: str) -> tuple[logging.Logger, Path]:  # Helper to attach console + shared file handler safely
    lg = logging.getLogger(logger_name)  # Retrieve or create a named logger (e.g., "p3t1cls1" or "p3t1cls2")
    lg.setLevel(logging.INFO)  # Record INFO and higher-severity messages
    lg.propagate = False  # Avoid duplicate messages in root logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")  # Consistent timestamped log line format

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in lg.handlers):  # Avoid duplicate console output
        ch = logging.StreamHandler()  # Create console handler for notebook cell output
        ch.setLevel(logging.INFO)  # Set console log level to INFO
        ch.setFormatter(fmt)  # Apply shared formatter
        lg.addHandler(ch)  # Attach console handler

    candidate_log_dirs = [  # Candidate paths for top-level logs folder
        Path("../../logs"),  # Relative path from capstone_part3
        Path("../logs"),  # One level up fallback
        Path("logs"),  # Local logs folder fallback
    ]
    log_dir = next((d for d in candidate_log_dirs if d.exists() and d.is_dir()), Path("logs"))  # Choose existing logs dir or ./logs
    log_dir.mkdir(parents=True, exist_ok=True)  # Ensure logs folder exists

    shared_log_path = log_dir / SHARED_LOG_FILENAME  # Full path to the combined p3t1cls1 + p3t1cls2 log file

    if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == shared_log_path.resolve() for h in lg.handlers):  # Prevent duplicate file handlers
        fh = logging.FileHandler(shared_log_path, mode="a", encoding="utf-8")  # Open in append ("a") mode so Cls2 appends after Cls1
        fh.setLevel(logging.INFO)  # Set file log level to INFO
        fh.setFormatter(fmt)  # Apply shared formatter
        lg.addHandler(fh)  # Attach file handler

    return lg, shared_log_path.resolve()  # Return configured logger and resolved log file path


# In[8]:


# p3t1cls1_log_to_shared
logger, shared_log_file = get_shared_logger("p3t1cls1")  # Initialize logger tagged as p3t1cls1 pointing to shared log file

logger.info("==========================================================")  # Visual separator for p3t1cls1 section
logger.info("STAGE: p3t1cls1 (Logistic Regression Baseline)")  # Identify stage in combined log
logger.info("Dataset: Traffic_Volume_HighRisk_Q1Q2.csv | Split: chronological 80/20")  # Record dataset and split rule
logger.info("Metrics -> Accuracy: 0.9501 | Precision: 0.7763 | F1: 0.8698 | ROC-AUC: 0.9894")  # Log Cls1 headline metrics[cite: 7]
logger.info("Combined log file location: %s", shared_log_file)  # Confirm exact path of shared log file


# In[ ]:




