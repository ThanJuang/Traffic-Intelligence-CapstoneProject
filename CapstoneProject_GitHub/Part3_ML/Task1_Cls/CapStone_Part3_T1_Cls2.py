#!/usr/bin/env python
# coding: utf-8

# In[1]:


# cls2_load
from datetime import datetime  # Import datetime to timestamp the Model 2 log file
from pathlib import Path  # Import Path for cross-platform file and folder paths
import logging  # Import logging for structured console and file log output
import numpy as np  # Import numpy for numerical operations
import pandas as pd  # Import pandas for tabular dataset loading and manipulation

logger = logging.getLogger("cls2_model")  # Create or retrieve a named logger for Model 2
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

run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # Generate a unique timestamp string for this Cls2 run
cls2_log_file = log_dir / f"cls2_high_risk_{run_timestamp}.log"  # Build the full path for the Model 2 log file

if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == cls2_log_file.resolve() for h in logger.handlers):  # Avoid attaching duplicate file handlers on re-run
    fh = logging.FileHandler(cls2_log_file, encoding="utf-8")  # Create file handler writing UTF-8 text to disk
    fh.setLevel(logging.INFO)  # Set file handler level to INFO
    fh.setFormatter(formatter)  # Apply the shared log format to the file handler
    logger.addHandler(fh)  # Attach the file handler so all logger calls save to the .log file

logger.info("Initialized Cls2 run log at: %s", cls2_log_file.resolve())  # Log the resolved path of the active Cls2 log file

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


# cls2_train_rf
from pathlib import Path  # Import Path for cross-platform file and directory handling
import logging  # Import logging for persistent combined run logging
import numpy as np  # Import numpy for numerical array operations
import pandas as pd  # Import pandas for tabular data handling and summary tables
from sklearn.compose import ColumnTransformer  # Import ColumnTransformer to route numeric vs. categorical columns
from sklearn.ensemble import RandomForestClassifier  # Import Random Forest bagging ensemble classifier
from sklearn.impute import SimpleImputer  # Import SimpleImputer to handle missing values safely
from sklearn.metrics import (  # Import the four headline evaluation metrics
    accuracy_score,  # Overall classification accuracy
    f1_score,  # F1 score for positive class high_risk == 1
    precision_score,  # Precision score for positive class high_risk == 1
    roc_auc_score,  # ROC-AUC score from predicted positive probabilities
)
from sklearn.pipeline import Pipeline  # Import Pipeline to bind preprocessing and model together cleanly
from sklearn.preprocessing import OneHotEncoder  # Import OneHotEncoder for categorical predictors

SHARED_LOG_FILENAME = "p3t1_cls1_cls2.log"  # Shared log file combining p3t1cls1 and p3t1cls2

candidate_log_dirs = [  # Candidate folders where p3t1_cls1_cls2.log may reside
    Path("."),  # Current directory (e.g., M33_CapstoneProject/logs when notebook is in logs/)
    Path("logs"),  # Subfolder ./logs if working from project root
    Path("../logs"),  # One level up fallback
    Path("../../logs"),  # Two levels up fallback
]
log_dir = next((d for d in candidate_log_dirs if d.exists() and d.is_dir()), Path("."))  # Choose existing log directory
shared_log_path = (log_dir / SHARED_LOG_FILENAME).resolve()  # Resolve full path to p3t1_cls1_cls2.log

logger = logging.getLogger("p3t1cls2")  # Retrieve or create logger named p3t1cls2
logger.setLevel(logging.INFO)  # Record INFO and higher severity messages
logger.propagate = False  # Prevent duplicate messages from propagating to root logger

formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")  # Consistent timestamped format

if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):  # Avoid duplicate console stream handlers
    ch = logging.StreamHandler()  # Create console handler for notebook output
    ch.setLevel(logging.INFO)  # Set console log level to INFO
    ch.setFormatter(formatter)  # Apply consistent formatter
    logger.addHandler(ch)  # Attach console handler

if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == shared_log_path for h in logger.handlers):  # Avoid duplicate file handlers pointing to same file
    fh = logging.FileHandler(shared_log_path, mode="a", encoding="utf-8")  # Open shared log file in append ("a") mode
    fh.setLevel(logging.INFO)  # Set file log level to INFO
    fh.setFormatter(formatter)  # Apply consistent formatter
    logger.addHandler(fh)  # Attach file handler so entries append after p3t1cls1

if "df" not in globals():  # Load dataset automatically if running standalone in a fresh kernel
    candidate_proxy_files = [  # Candidate locations for Traffic_Volume_HighRisk_Q1Q2.csv
        Path.home() / "Desktop" / "ML-AI" / "Module33_CapstoneProject" / "Instructions&Data" / "Traffic_Volume_HighRisk_Q1Q2.csv",  # Primary Desktop path
        Path("../Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Relative path from M33_CapstoneProject/logs
        Path("../../Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Two levels up fallback
        Path("Instructions&Data/Traffic_Volume_HighRisk_Q1Q2.csv"),  # Local fallback
    ]
    proxy_path = next((p for p in candidate_proxy_files if p.exists()), None)  # Find first existing dataset file
    if proxy_path is None:  # Raise explicit error if dataset cannot be found
        raise FileNotFoundError("Traffic_Volume_HighRisk_Q1Q2.csv not found.")  # Stop execution
    df = pd.read_csv(proxy_path)  # Load dataset into DataFrame

if "date_time" in df.columns:  # Ensure chronological ordering before splitting
    df["date_time_parsed"] = pd.to_datetime(df["date_time"], errors="coerce")  # Parse timestamp strings to datetime64
    df = df.sort_values("date_time_parsed", kind="mergesort").reset_index(drop=True)  # Sort chronologically and reset index

TARGET_COL = "high_risk"  # Binary target column name

STRICT_FORBIDDEN_COLS = {  # Guardrail list of forbidden / leaky / reference columns
    "traffic_volume",  # Raw traffic volume
    "traffic_volume_01",  # Scaled traffic volume
    "congestion_4tier",  # 4-tier congestion label
    "congestion_category",  # Quartile congestion label
    "high_risk",  # Target column itself
    "date_time",  # Raw timestamp string
    "date_time_parsed",  # Parsed timestamp helper column
}

feature_cols = [c for c in df.columns if c not in STRICT_FORBIDDEN_COLS]  # Select all safe non-leaking features
assert len(set(feature_cols).intersection(STRICT_FORBIDDEN_COLS)) == 0, "Leakage guardrail violated!"  # Hard assertion against leakage

X = df[feature_cols].copy()  # Feature matrix X
y = df[TARGET_COL].astype(int).copy()  # Target vector y

split_idx = int(len(df) * 0.80)  # Index for 80% chronological train / 20% chronological test split
X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()  # Slice features chronologically
y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()  # Slice targets chronologically

numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()  # Numeric feature columns (no scaling needed for RF)
categorical_cols = [c for c in X_train.columns if c not in numeric_cols]  # Categorical feature columns

numeric_transformer = Pipeline(steps=[  # Numeric preprocessing step for Random Forest
    ("imputer", SimpleImputer(strategy="median")),  # Impute missing numeric values using training median
])

categorical_transformer = Pipeline(steps=[  # Categorical preprocessing step for Random Forest
    ("imputer", SimpleImputer(strategy="most_frequent")),  # Impute missing categories using training mode
    ("onehot", OneHotEncoder(handle_unknown="ignore")),  # One-hot encode categories while ignoring unseen test categories
])

preprocessor = ColumnTransformer(transformers=[  # Combine numeric and categorical transformers
    ("num", numeric_transformer, numeric_cols),  # Apply numeric imputer
    ("cat", categorical_transformer, categorical_cols),  # Apply categorical imputer + one-hot encoder
])

rf_params = {  # Locked-in Random Forest hyperparameters
    "n_estimators": 300,  # Number of bagged decision trees in the forest
    "max_depth": 15,  # Maximum depth per tree chosen by user
    "min_samples_split": 10,  # Minimum samples required to split an internal node chosen by user
    "min_samples_leaf": 10,  # Minimum samples required at a leaf node chosen by user
    "class_weight": "balanced_subsample",  # Bootstrap-level class weighting for imbalanced high_risk target
    "n_jobs": -1,  # Use all available CPU cores for parallel tree fitting
    "random_state": 42,  # Fixed seed for reproducible bagging and feature subsampling
}

clf2_pipeline = Pipeline(steps=[  # End-to-end Model 2 pipeline
    ("preprocessor", preprocessor),  # Fit preprocessing strictly on X_train
    ("classifier", RandomForestClassifier(**rf_params)),  # Bagged Random Forest classifier
])

logger.info("==========================================================")  # Section separator in shared log
logger.info("STAGE: p3t1cls2 (Random Forest Bagging Ensemble)")  # Log model stage name
logger.info("Split: chronological 80/20 | Train: %d | Test: %d | Features: %d", len(X_train), len(X_test), len(feature_cols))  # Log split & feature counts
logger.info("RF Hyperparameters: %s", rf_params)  # Log locked-in RF hyperparameters

clf2_pipeline.fit(X_train, y_train)  # Fit preprocessor and Random Forest on training set

y_pred = clf2_pipeline.predict(X_test)  # Predict class labels (0/1) on test set
y_proba = clf2_pipeline.predict_proba(X_test)[:, 1]  # Predict positive-class probabilities on test set

acc = accuracy_score(y_test, y_pred)  # Compute test Accuracy
prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)  # Compute test Precision
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)  # Compute test F1 score
roc_auc = roc_auc_score(y_test, y_proba)  # Compute test ROC-AUC

cls2_metrics = {  # Dictionary of the four headline metrics
    "Model": "p3t1cls2_RandomForest",  # Model identifier
    "Accuracy": round(float(acc), 4),  # Accuracy score
    "Precision": round(float(prec), 4),  # Precision score
    "F1": round(float(f1), 4),  # F1 score
    "ROC_AUC": round(float(roc_auc), 4),  # ROC-AUC score
}

logger.info(  # Log headline metrics in a single clean line to shared log file
    "Metrics -> Accuracy: %.4f | Precision: %.4f | F1: %.4f | ROC-AUC: %.4f",  # Format string
    acc,  # Accuracy value
    prec,  # Precision value
    f1,  # F1 value
    roc_auc,  # ROC-AUC value
)
logger.info("Appended p3t1cls2 results to: %s", shared_log_path)  # Confirm shared log path

pd.DataFrame([cls2_metrics])  # Display four headline metrics as a clean summary table


# In[3]:


# cls2_roc_curve
from sklearn.metrics import roc_auc_score, roc_curve  # Import ROC curve and ROC-AUC scoring functions
import matplotlib.pyplot as plt  # Import matplotlib to plot the ROC curve figure

logger.info("=== Plotting Model 2 (Random Forest) ROC Curve ===")  # Log start of Cls2 ROC curve plotting

y_proba = clf2_pipeline.predict_proba(X_test)[:, 1]  # Predict positive-class (high_risk == 1) probabilities on X_test
fpr, tpr, thresholds = roc_curve(y_test, y_proba)  # Compute False Positive Rate, True Positive Rate, and thresholds
roc_auc = roc_auc_score(y_test, y_proba)  # Compute test set ROC-AUC score

logger.info("p3t1cls2 Test ROC-AUC: %.4f (across %d test rows)", roc_auc, len(y_test))  # Log ROC-AUC to shared log file

fig, ax = plt.subplots(figsize=(7, 6))  # Create a clear figure for the ROC curve
ax.plot(fpr, tpr, linewidth=2.2, label=f"Random Forest (AUC = {roc_auc:.4f})")  # Plot RF ROC curve with AUC label
ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="gray", label="Random Classifier (AUC = 0.5000)")  # Plot diagonal chance line
ax.set_xlim([0.0, 1.0])  # Set x-axis range from 0.0 to 1.0
ax.set_ylim([0.0, 1.05])  # Set y-axis range slightly above 1.0 for readability
ax.set_xlabel("False Positive Rate (1 - Specificity)")  # Label horizontal axis
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")  # Label vertical axis
ax.set_title("Model 2 ROC Curve — Random Forest (p3t1cls2)")  # Add chart title
ax.legend(loc="lower right")  # Place legend in lower-right corner
ax.grid(True, linestyle=":", alpha=0.6)  # Add light gridlines
plt.tight_layout()  # Adjust spacing so labels are not clipped
plt.show()  # Render the ROC curve in Jupyter output

logger.info("p3t1cls2 ROC curve plotted; log file at: %s", shared_log_path)  # Confirm shared log file path


# In[4]:


# p3t1_compare_cls1_cls2
comparison_df = pd.DataFrame([  # Build side-by-side comparison table including Cls1 L2 regularization
    {
        "Model": "p3t1cls1 (Logistic Regression)",  # Model 1 label
        "Ensemble_Type": "Linear (Single Model)",  # Model 1 structure
        "Key_Hyperparams": "penalty='l2' (default C=1.0), max_iter=1000, class_weight='balanced', random_state=42",  # Cls1 regularization + major params
        "Accuracy": 0.9501,  # Cls1 test accuracy
        "Precision": 0.7763,  # Cls1 test precision
        "F1": 0.8698,  # Cls1 test F1
        "ROC_AUC": 0.9894,  # Cls1 test ROC-AUC
    },
    {
        "Model": "p3t1cls2 (Random Forest)",  # Model 2 label
        "Ensemble_Type": "Bagging (300 Trees)",  # Model 2 structure
        "Key_Hyperparams": "n_estimators=300, max_depth=15, min_samples_split=10, min_samples_leaf=10, class_weight='balanced_subsample'",  # Major Cls2 params
        "Accuracy": round(float(acc), 4),  # Cls2 test accuracy
        "Precision": round(float(prec), 4),  # Cls2 test precision
        "F1": round(float(f1), 4),  # Cls2 test F1
        "ROC_AUC": round(float(roc_auc), 4),  # Cls2 test ROC-AUC
    },
])

logger.info("==========================================================")  # Section divider in shared log
logger.info("STAGE: p3t1_comparison (Cls1 Logistic Regression vs. Cls2 Random Forest)")  # Comparison header
for _, row in comparison_df.iterrows():  # Log each model's full comparison line to shared log
    logger.info(  # Write structured comparison entry to p3t1_cls1_cls2.log
        "%s | Type: %s | Params: [%s] | Acc: %.4f | Prec: %.4f | F1: %.4f | AUC: %.4f",  # Format string
        row["Model"],  # Model label
        row["Ensemble_Type"],  # Model structure
        row["Key_Hyperparams"],  # Major hyperparameters + regularization
        row["Accuracy"],  # Accuracy
        row["Precision"],  # Precision
        row["F1"],  # F1 score
        row["ROC_AUC"],  # ROC-AUC
    )

comparison_df  # Display comparison table in Jupyter output


# In[ ]:




