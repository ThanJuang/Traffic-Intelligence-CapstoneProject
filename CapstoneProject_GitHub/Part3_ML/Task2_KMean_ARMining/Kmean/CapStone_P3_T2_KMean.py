#!/usr/bin/env python
# coding: utf-8

# In[2]:


# p3t2_shared_log_cell1_setup_data  # Code box name for shared Task 2 (K-Means & Association Rule Mining) setup and logging
import logging  # Standard logging module for shared Task 2 experiment traceability
from pathlib import Path  # Path handling across project roots, logs, and artifacts
import sys  # System utilities for console stream output
import joblib  # Artifact serialization/deserialization for Task 2 models
import numpy as np  # Numerical operations and array handling
import pandas as pd  # DataFrame loading, ordering, and profiling
from sklearn.cluster import KMeans  # Single K-Means clustering algorithm
from sklearn.metrics import silhouette_score  # Cluster quality evaluation metric
from sklearn.preprocessing import StandardScaler  # Feature scaling before K-Means

# Resolve project root so logs/ sits cleanly under M33_CapstoneProject/logs/ regardless of current notebook folder
cwd = Path.cwd().resolve()  # Current working directory
project_root = (  # Identify M33_CapstoneProject root directory
    cwd.parent  # If running inside a subfolder like notebooks/, step up one level
    if (cwd / "logs").exists() is False and (cwd.parent / "logs").exists()  # Check parent for logs/
    else (cwd if cwd.name == "M33_CapstoneProject" or (cwd / "logs").exists() else Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"))  # Fallback root
)  # End project_root resolution

log_dir = project_root / "logs"  # Shared logs folder matching previous cls/rgs logs
log_dir.mkdir(parents=True, exist_ok=True)  # Ensure logs directory exists
log_path = log_dir / "P3T2.log"  # Shared Task 2 destination log file for both K-Means and Association Rule Mining

logger = logging.getLogger("P3T2_shared_logger")  # Shared logger across K-Means and Association Rule Mining in Task 2
logger.setLevel(logging.INFO)  # Log INFO and higher messages
logger.propagate = False  # Avoid duplicate messages in root logger

if not logger.handlers:  # Prevent duplicate file/stream handlers on repeated cell runs
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")  # Append to shared P3T2.log
    stream_handler = logging.StreamHandler(sys.stdout)  # Print log output to notebook console
    formatter = logging.Formatter(  # Match standard timestamped log formatting
        "%(asctime)s | %(levelname)s | %(message)s",  # Log message template
        datefmt="%Y-%m-%d %H:%M:%S",  # Timestamp format
    )  # End formatter
    file_handler.setFormatter(formatter)  # Attach formatter to file handler
    stream_handler.setFormatter(formatter)  # Attach formatter to console handler
    logger.addHandler(file_handler)  # Add file handler to logger
    logger.addHandler(stream_handler)  # Add console handler to logger

logger.info("=== Task 2 (P3T2) Shared Log Initialized | Destination: %s ===", log_path)  # Confirm shared log file

# Locate and load the Q1Q2 dataset from candidate directories
search_roots = [  # Candidate directories containing the Q1Q2 dataset
    project_root / "Instructions&Data",  # Capstone Instructions&Data subfolder
    project_root,  # Capstone root folder
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"),  # Explicit Windows data path
    Path(r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject"),  # Explicit Windows project path
    Path("."),  # Current working directory
    Path(".."),  # Parent directory
    Path("../Instructions&Data"),  # Sibling data directory
]  # End search_roots

matches = []  # Collect matching dataset paths
for root in search_roots:  # Scan candidate directories
    if root.exists():  # Check directory exists
        matches.extend(sorted(root.rglob("Traffic_Volume_HighRisk_Q1Q2*")))  # Find matching Q1Q2 files

if not matches:  # Raise clear error if dataset is missing
    raise FileNotFoundError("Could not locate Traffic_Volume_HighRisk_Q1Q2 dataset in search_roots.")  # Missing file error

unique_matches = list(dict.fromkeys(p.resolve() for p in matches))  # Deduplicate paths preserving order
csv_matches = [p for p in unique_matches if p.suffix.lower() == ".csv"]  # Prefer CSV file when available
data_path = csv_matches[0] if csv_matches else unique_matches[0]  # Selected dataset file path

df_p3t2 = (  # Load dataset into shared Task 2 DataFrame
    pd.read_csv(data_path)  # Read CSV format
    if data_path.suffix.lower() == ".csv"  # Verify CSV extension
    else pd.read_excel(data_path)  # Read Excel format
)  # End df_p3t2 load

# Parse timestamp column if present and sort chronologically
dt_col = next((c for c in ["date_time_parsed", "date_time", "_sort_dt"] if c in df_p3t2.columns), None)  # Locate datetime col
if dt_col is not None:  # Sort chronologically if available
    df_p3t2[dt_col] = pd.to_datetime(df_p3t2[dt_col], errors="coerce")  # Convert to datetime64
    df_p3t2 = df_p3t2.sort_values(dt_col).reset_index(drop=True)  # Sort by time and reset index

logger.info("[P3T2 | DATA_LOAD] Source: %s | Shape: %s", data_path, df_p3t2.shape)  # Log loaded dataset metadata
logger.info("[P3T2 | DATA_LOAD] Columns (%d): %s", len(df_p3t2.columns), list(df_p3t2.columns))  # Log available columns


# In[3]:


# p3t2_kmeans_cell2_inspect_features_and_shape  # Code box name for K-Means data inspection, shape, and feature setup
import numpy as np  # Numerical computing for missing/infinite checks and severity scoring
import pandas as pd  # DataFrame manipulation and summary diagnostics

logger.info("=== [P3T2 | KMEANS | CELL 2] Dataset Shape & Feature Readiness Check Started ===")  # Log start of cell 2

# 1. Inspect dataset shape, duplicates, and missing values
n_rows_raw, n_cols_raw = df_p3t2.shape  # Capture raw rows and columns
exact_dup_rows = int(df_p3t2.duplicated().sum())  # Count exact duplicate rows
dup_dt_rows = int(df_p3t2.duplicated(subset=[dt_col]).sum()) if dt_col and dt_col in df_p3t2.columns else 0  # Count duplicate timestamps
missing_by_col = df_p3t2.isna().sum()  # Missing count per column
cols_with_missing = {col: int(cnt) for col, cnt in missing_by_col.items() if cnt > 0}  # Filter columns having NaNs

logger.info(  # Log dataset dimensions and duplicate diagnostics
    "[P3T2 | KMEANS] Raw Shape: (%d, %d) | Exact Duplicate Rows: %d | Duplicate Timestamp Rows: %d",  # Log format
    n_rows_raw, n_cols_raw, exact_dup_rows, dup_dt_rows,  # Log values
)  # End log call
logger.info("[P3T2 | KMEANS] Columns with Missing Values: %s", cols_with_missing if cols_with_missing else "None (0 NaNs)")  # Log missingness

# 2. Construct a clean numeric weather severity index if not already present
if "weather_severity" not in df_p3t2.columns:  # Build composite weather severity score from available weather columns
    severity_score = pd.Series(0.0, index=df_p3t2.index, dtype=float)  # Base severity (0.0 for clear/calm)

    if "weather_main" in df_p3t2.columns:  # Map weather_main categories to severity weights
        w_label = df_p3t2["weather_main"].astype(str).str.strip()  # Normalize string labels
        weather_weight_map = {  # Domain severity weights for weather_main categories
            "Clear": 0.0,         # Clear sky
            "Clouds": 0.25,       # Cloud cover
            "Haze": 0.4,          # Long-range haze
            "Mist": 0.75,         # Close-range mist
            "Smoke": 1.0,         # Smoke visibility reduction
            "Drizzle": 1.0,       # Light drizzle
            "Fog": 1.25,          # Dense fog visibility reduction
            "Rain": 1.5,          # Rain precipitation
            "Snow": 2.25,         # Snow precipitation/traction hazard
            "Squall": 2.5,        # High-wind squall
            "Thunderstorm": 2.5,  # Storm hazard
        }  # End weather_weight_map
        severity_score = w_label.map(weather_weight_map).fillna(0.0).astype(float)  # Apply mapped severity weights

    if "rain_1h" in df_p3t2.columns:  # Add incremental contribution from hourly rain volume
        rain_vals = pd.to_numeric(df_p3t2["rain_1h"], errors="coerce").fillna(0.0).clip(lower=0.0)  # Non-negative rain_1h
        severity_score = severity_score + np.log1p(rain_vals) * 0.35  # Bounded rain intensity boost

    if "snow_1h" in df_p3t2.columns:  # Add incremental contribution from hourly snow volume
        snow_vals = pd.to_numeric(df_p3t2["snow_1h"], errors="coerce").fillna(0.0).clip(lower=0.0)  # Non-negative snow_1h
        severity_score = severity_score + np.log1p(snow_vals) * 0.50  # Bounded snow intensity boost

    if "is_adverse_weather" in df_p3t2.columns:  # Ensure adverse weather flag adds slight floor if active
        adv_vals = pd.to_numeric(df_p3t2["is_adverse_weather"], errors="coerce").fillna(0.0).clip(0.0, 1.0)  # Adverse indicator
        severity_score = np.maximum(severity_score, adv_vals * 1.0)  # At least 1.0 when adverse weather is flagged

    df_p3t2["weather_severity"] = severity_score.round(4)  # Store rounded weather_severity column

# 3. Select core K-Means clustering candidate features (hour, cyclical hour, traffic_volume, weather_severity)
candidate_cluster_cols = [  # Core variables representing time-of-day, traffic volume, and weather severity
    "hour",              # Hour of day (0..23)
    "hour_sin",          # Cyclical sine encoding of hour
    "hour_cos",          # Cyclical cosine encoding of hour
    "traffic_volume",    # Corridor traffic volume
    "weather_severity",  # Engineered numeric weather severity index
]  # End candidate_cluster_cols

cluster_feature_cols = [c for c in candidate_cluster_cols if c in df_p3t2.columns]  # Keep columns present in DataFrame
missing_required_cols = [c for c in ["hour", "traffic_volume", "weather_severity"] if c not in cluster_feature_cols]  # Check essentials
if missing_required_cols:  # Raise explicit error if core clustering columns are absent
    raise KeyError(f"Missing required clustering columns: {missing_required_cols}")  # Missing column error

# Ensure numeric types and inspect non-finite / NaN rows in clustering features
X_cluster_raw = df_p3t2[cluster_feature_cols].apply(pd.to_numeric, errors="coerce")  # Coerce all clustering features to numeric
valid_mask = np.isfinite(X_cluster_raw.to_numpy(dtype=float)).all(axis=1)  # Identify rows with all finite feature values
dropped_invalid_rows = int((~valid_mask).sum())  # Count rows excluded due to NaN/Inf in clustering features

df_kmeans_ready = df_p3t2.loc[valid_mask].reset_index(drop=True)  # Clean DataFrame aligned with valid clustering rows
X_cluster = X_cluster_raw.loc[valid_mask].reset_index(drop=True)  # Final numeric feature matrix for K-Means

logger.info(  # Log final K-Means feature matrix shape and dropped invalid rows
    "[P3T2 | KMEANS] Clustering Feature Matrix Shape: %s | Features: %s | Dropped Non-Finite Rows: %d",  # Log template
    X_cluster.shape, cluster_feature_cols, dropped_invalid_rows,  # Log values
)  # End log call

# Log summary statistics (min, mean, median, std, max) for each clustering feature
desc_stats = X_cluster.describe().T[["min", "mean", "50%", "std", "max"]].rename(columns={"50%": "median"})  # Summary table
for feat_name, stat_row in desc_stats.iterrows():  # Log each feature's distribution diagnostics
    logger.info(  # Log per-feature summary statistics
        "[P3T2 | KMEANS | STATS] %-18s -> min=%.4f | mean=%.4f | median=%.4f | std=%.4f | max=%.4f",  # Stats format
        feat_name, stat_row["min"], stat_row["mean"], stat_row["median"], stat_row["std"], stat_row["max"],  # Stats values
    )  # End per-feature log

# Display summary DataFrame in notebook output
display(desc_stats.round(4))  # Show clean feature summary table


# In[4]:


# p3t2_kmeans_cell3_k_sweep_elbow_silhouette  # Code box name for K-Means k=3..6 sweep (Elbow + Silhouette) and logging
import matplotlib.pyplot as plt  # Plotting library for Elbow and Silhouette diagnostic charts
import numpy as np  # Numerical operations for array checks and metric summaries
import pandas as pd  # DataFrame manipulation for sweep results
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Silhouette score for evaluating k=3..6
from sklearn.preprocessing import StandardScaler  # Feature standardization prior to K-Means

logger.info("=== [P3T2 | KMEANS | CELL 3] k=3..6 Sweep (Elbow Inertia & Silhouette) Started ===")  # Log start of cell 3

# 1. Assemble Approach B feature set: cyclical hour (hour_sin, hour_cos) + traffic_volume + weather_severity + is_weekend
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Compute cyclical hour columns if absent
    hour_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Parse hour as numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * hour_num / 24.0)  # Sine encoding for 24-hour cycle
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * hour_num / 24.0)  # Cosine encoding for 24-hour cycle

approach_b_cols = [  # Features used inside K-Means fit (explained in plain clock hours & corridor metrics outside)
    "hour_sin",          # Smooth circular hour component (sine)
    "hour_cos",          # Smooth circular hour component (cosine)
    "traffic_volume",    # Corridor traffic volume
    "weather_severity",  # Numeric weather severity index
    "is_weekend",        # Weekend indicator flag
]  # End approach_b_cols

missing_b_cols = [c for c in approach_b_cols if c not in df_p3t2.columns]  # Check for any missing columns
if missing_b_cols:  # Raise explicit error if any required feature is missing
    raise KeyError(f"Missing required Approach B features in df_p3t2: {missing_b_cols}")  # Missing column error

X_b_raw = df_p3t2[approach_b_cols].apply(pd.to_numeric, errors="coerce")  # Coerce selected features to numeric
valid_b_mask = np.isfinite(X_b_raw.to_numpy(dtype=float)).all(axis=1)  # Filter rows with finite feature values
dropped_b_rows = int((~valid_b_mask).sum())  # Count dropped non-finite rows

df_k_base = df_p3t2.loc[valid_b_mask].reset_index(drop=True)  # Aligned DataFrame for clustering and profiling
X_b_unscaled = X_b_raw.loc[valid_b_mask].reset_index(drop=True)  # Unscaled feature matrix for Approach B

# 2. Standardize features with StandardScaler so no feature dominates Euclidean distance
scaler_k = StandardScaler()  # Zero-mean, unit-variance scaler
X_k_scaled = scaler_k.fit_transform(X_b_unscaled)  # Fit and transform K-Means feature matrix

logger.info(  # Log feature matrix setup and scaling completion
    "[P3T2 | KMEANS | SWEEP] Features: %s | Rows: %d | Dropped Non-Finite: %d | Scaler: StandardScaler",  # Log format
    approach_b_cols, X_k_scaled.shape[0], dropped_b_rows,  # Log values
)  # End log call

# 3. Sweep k in [3, 4, 5, 6] with n_init=20, max_iter=300, algorithm="lloyd", random_state=42
k_candidates = [3, 4, 5, 6]  # Candidate cluster counts to evaluate
n_init_val = 20  # Number of random centroid initializations
max_iter_val = 300  # Maximum EM iterations per initialization
algo_val = "lloyd"  # Classic exact K-Means algorithm
random_seed = 42  # Reproducibility seed

sweep_rows = []  # Store per-k evaluation metrics
fitted_models_by_k = {}  # Cache fitted KMeans models for quick reuse in next cell

for k_val in k_candidates:  # Evaluate each candidate k
    km_temp = KMeans(  # Configure single K-Means model for candidate k
        n_clusters=k_val,  # Number of clusters
        init="k-means++",  # Smart centroid seeding
        n_init=n_init_val,  # 20 initializations for centroid stability
        max_iter=max_iter_val,  # Cap at 300 iterations (stops early via tol)
        algorithm=algo_val,  # Standard Lloyd algorithm
        random_state=random_seed,  # Fixed seed for reproducibility
    )  # End km_temp
    labels_temp = km_temp.fit_predict(X_k_scaled)  # Fit model and assign cluster labels
    inertia_val = float(km_temp.inertia_)  # Within-cluster sum of squares (inertia)
    sil_val = float(silhouette_score(X_k_scaled, labels_temp, sample_size=15000, random_state=random_seed))  # Silhouette score
    n_iter_val = int(km_temp.n_iter_)  # Iterations run in best initialization
    cluster_counts = pd.Series(labels_temp).value_counts().sort_index().to_dict()  # Cluster sizes

    sweep_rows.append({  # Append sweep summary row
        "k": k_val,  # Cluster count
        "inertia": inertia_val,  # Within-cluster SSE
        "silhouette_score": sil_val,  # Mean silhouette coefficient
        "n_iter": n_iter_val,  # Iterations to converge
        "cluster_sizes": str(cluster_counts),  # Per-cluster row counts
    })  # End append
    fitted_models_by_k[k_val] = km_temp  # Cache fitted model

    logger.info(  # Log per-k metrics to shared P3T2.log
        "[P3T2 | KMEANS | k=%d] inertia=%.2f | silhouette=%.4f | n_iter=%d | sizes=%s",  # Log template
        k_val, inertia_val, sil_val, n_iter_val, cluster_counts,  # Log values
    )  # End per-k log

df_k_sweep = pd.DataFrame(sweep_rows)  # Convert sweep results to DataFrame
best_sil_k = int(df_k_sweep.loc[df_k_sweep["silhouette_score"].idxmax(), "k"])  # Highest silhouette k
logger.info("[P3T2 | KMEANS | SWEEP_DONE] Highest Silhouette k=%d | Sweep Table Logged", best_sil_k)  # Log sweep summary

# 4. Plot Elbow (Inertia) and Silhouette Score across k=3..6
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))  # Two side-by-side diagnostic plots

axes[0].plot(df_k_sweep["k"], df_k_sweep["inertia"], marker="o", linewidth=2)  # Elbow curve
axes[0].set_title("Elbow Curve (Inertia vs. k)")  # Chart 1 title
axes[0].set_xlabel("Number of Clusters (k)")  # X-axis label
axes[0].set_ylabel("Inertia (Within-Cluster SSE)")  # Y-axis label
axes[0].set_xticks(k_candidates)  # Show integer k ticks
axes[0].grid(True, alpha=0.3)  # Subtle grid

axes[1].plot(df_k_sweep["k"], df_k_sweep["silhouette_score"], marker="s", linewidth=2)  # Silhouette curve
axes[1].set_title("Silhouette Score vs. k")  # Chart 2 title
axes[1].set_xlabel("Number of Clusters (k)")  # X-axis label
axes[1].set_ylabel("Silhouette Score")  # Y-axis label
axes[1].set_xticks(k_candidates)  # Show integer k ticks
axes[1].grid(True, alpha=0.3)  # Subtle grid

plt.tight_layout()  # Prevent overlapping labels
plt.show()  # Render diagnostic charts

display(df_k_sweep.round({"inertia": 2, "silhouette_score": 4}))  # Display sweep comparison table


# In[5]:


# p3t2_kmeans_cell4_fit_k5_profile_and_viz  # Code box name for fitting single K-Means (k=5), profiling, logging, and 2D/3D plots
import matplotlib.pyplot as plt  # 2D and 3D plotting library
import numpy as np  # Numerical operations and sampling for dense scatter plots
import pandas as pd  # DataFrame profiling and summary aggregation

logger.info("=== [P3T2 | KMEANS | CELL 4] Fitting Final Single Model (k=5), Profiling & Visualizations ===")  # Log start of cell 4

# 1. Select k=5 model (reusing fitted_models_by_k[5] if present, else fitting fresh with identical hyperparameters)
FINAL_K = 5  # Chosen number of clusters
if "fitted_models_by_k" in globals() and FINAL_K in fitted_models_by_k:  # Reuse cached model if available
    kmeans_final = fitted_models_by_k[FINAL_K]  # Use k=5 model from sweep
    cluster_labels = kmeans_final.labels_  # Cluster assignments for all rows
else:  # Fit single K-Means model directly if Cell 3 wasn't run in current session
    from sklearn.cluster import KMeans  # Import KMeans for standalone execution
    from sklearn.preprocessing import StandardScaler  # Import StandardScaler for standalone execution

    if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Ensure cyclical hour features exist
        h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Parse hour as numeric
        df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Compute hour_sin
        df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Compute hour_cos

    approach_b_cols = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]  # Approach B feature set
    X_b_raw = df_p3t2[approach_b_cols].apply(pd.to_numeric, errors="coerce")  # Coerce features to numeric
    valid_b_mask = np.isfinite(X_b_raw.to_numpy(dtype=float)).all(axis=1)  # Keep finite rows
    df_k_base = df_p3t2.loc[valid_b_mask].reset_index(drop=True)  # Clean base DataFrame
    X_b_unscaled = X_b_raw.loc[valid_b_mask].reset_index(drop=True)  # Unscaled features
    scaler_k = StandardScaler()  # Initialize StandardScaler
    X_k_scaled = scaler_k.fit_transform(X_b_unscaled)  # Fit and transform scaled matrix

    kmeans_final = KMeans(  # Fit single k=5 K-Means model
        n_clusters=FINAL_K,  # 5 clusters
        init="k-means++",  # Smart centroid initialization
        n_init=20,  # 20 initializations for stability
        max_iter=300,  # Maximum iterations per run
        algorithm="lloyd",  # Exact Lloyd algorithm
        random_state=42,  # Reproducible seed
    )  # End kmeans_final
    cluster_labels = kmeans_final.fit_predict(X_k_scaled)  # Fit and predict cluster labels

df_clustered = df_k_base.copy()  # Copy base DataFrame to attach cluster labels cleanly
df_clustered["cluster"] = cluster_labels  # Assign cluster ID (0..4) to each row

# 2. Build plain-English cluster summary table using human-readable corridor metrics
agg_spec = {  # Aggregation dictionary for readable cluster interpretation
    "rows": ("cluster", "count"),  # Number of records in cluster
    "share_pct": ("cluster", lambda s: len(s) / len(df_clustered) * 100.0),  # Share of dataset (%)
    "mean_hour": ("hour", "mean"),  # Average clock hour (0..23)
    "median_hour": ("hour", "median"),  # Median clock hour (0..23)
    "mean_traffic_vol": ("traffic_volume", "mean"),  # Average corridor traffic volume
    "median_traffic_vol": ("traffic_volume", "median"),  # Median corridor traffic volume
    "mean_weather_sev": ("weather_severity", "mean"),  # Average weather severity index
    "weekend_pct": ("is_weekend", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0),  # Share on weekends (%)
}  # End agg_spec

if "high_risk" in df_clustered.columns:  # Include high_risk rate when available in dataset
    agg_spec["high_risk_pct"] = ("high_risk", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0)  # High-risk share (%)

if "weather_main" in df_clustered.columns:  # Include top weather category per cluster
    agg_spec["top_weather"] = ("weather_main", lambda s: s.astype(str).mode().iloc[0] if not s.mode().empty else "N/A")  # Mode weather

cluster_profile = df_clustered.groupby("cluster", as_index=True).agg(**agg_spec)  # Compute per-cluster summary
cluster_profile["share_pct"] = cluster_profile["share_pct"].round(2)  # Round share percentage
cluster_profile["mean_hour"] = cluster_profile["mean_hour"].round(2)  # Round mean hour
cluster_profile["median_hour"] = cluster_profile["median_hour"].round(1)  # Round median hour
cluster_profile["mean_traffic_vol"] = cluster_profile["mean_traffic_vol"].round(1)  # Round mean volume
cluster_profile["median_traffic_vol"] = cluster_profile["median_traffic_vol"].round(1)  # Round median volume
cluster_profile["mean_weather_sev"] = cluster_profile["mean_weather_sev"].round(3)  # Round weather severity
cluster_profile["weekend_pct"] = cluster_profile["weekend_pct"].round(1)  # Round weekend percentage
if "high_risk_pct" in cluster_profile.columns:  # Round high_risk_pct if present
    cluster_profile["high_risk_pct"] = cluster_profile["high_risk_pct"].round(2)  # Round high-risk percentage

logger.info("[P3T2 | KMEANS | FINAL_k=%d] inertia=%.2f | n_iter=%d", FINAL_K, float(kmeans_final.inertia_), int(kmeans_final.n_iter_))  # Log final model fit stats
for cid, r in cluster_profile.iterrows():  # Log each cluster's plain-language profile to P3T2.log
    hr_str = f" | high_risk={r['high_risk_pct']:.2f}%" if "high_risk_pct" in r else ""  # Optional high-risk string
    w_str = f" | top_weather={r['top_weather']}" if "top_weather" in r else ""  # Optional top weather string
    logger.info(  # Log per-cluster summary line
        "[P3T2 | KMEANS | CLUSTER %d] n=%d (%.2f%%) | hour=%.2f (med %.1f) | vol=%.1f (med %.1f) | weather_sev=%.3f | weekend=%.1f%%%s%s",  # Log template
        int(cid), int(r["rows"]), r["share_pct"], r["mean_hour"], r["median_hour"], r["mean_traffic_vol"], r["median_traffic_vol"], r["mean_weather_sev"], r["weekend_pct"], w_str, hr_str,  # Log values
    )  # End per-cluster log

# Sample up to 8,000 rows for crisp scatter rendering without overplotting clutter
plot_n = min(8000, len(df_clustered))  # Scatter sample size
df_plot = df_clustered.sample(n=plot_n, random_state=42)  # Reproducible random sample for scatter plots
cmap = plt.get_cmap("tab10")  # Distinct categorical colormap for clusters 0..4

# 3. 2D Graph Pair: (Left) Traffic Volume vs. Hour [0-23], (Right) Traffic Volume vs. Weather Severity
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))  # Side-by-side 2D scatter pair

for cid in sorted(df_plot["cluster"].unique()):  # Plot each cluster separately for clean legend
    sub = df_plot[df_plot["cluster"] == cid]  # Subset rows for cluster cid
    color = cmap(int(cid) % 10)  # Cluster color
    axes[0].scatter(sub["hour"], sub["traffic_volume"], s=10, alpha=0.35, color=color, label=f"Cluster {cid}")  # Volume vs Hour
    axes[1].scatter(sub["weather_severity"], sub["traffic_volume"], s=10, alpha=0.35, color=color, label=f"Cluster {cid}")  # Volume vs Weather

axes[0].set_title("Traffic Volume vs. Hour of Day (by Cluster)")  # Left plot title
axes[0].set_xlabel("Hour of Day (0–23)")  # Plain clock-hour x-axis (no hour_sin/hour_cos)
axes[0].set_ylabel("Traffic Volume")  # Y-axis label
axes[0].set_xticks(range(0, 24, 2))  # Every 2 hours tick
axes[0].grid(True, alpha=0.25)  # Light grid
axes[0].legend(title="Cluster", markerscale=2.0, loc="best", frameon=True)  # Legend

axes[1].set_title("Traffic Volume vs. Weather Severity (by Cluster)")  # Right plot title
axes[1].set_xlabel("Weather Severity Index")  # X-axis label
axes[1].set_ylabel("Traffic Volume")  # Y-axis label
axes[1].grid(True, alpha=0.25)  # Light grid
axes[1].legend(title="Cluster", markerscale=2.0, loc="best", frameon=True)  # Legend

plt.tight_layout()  # Adjust spacing
plt.show()  # Render 2D pair

# 4. 3D Visualization: Hour [0-23] x Traffic Volume x Weather Severity colored by Cluster
fig_3d = plt.figure(figsize=(9.5, 7.0))  # 3D figure canvas
ax_3d = fig_3d.add_subplot(111, projection="3d")  # 3D axes

for cid in sorted(df_plot["cluster"].unique()):  # Plot each cluster in 3D space
    sub = df_plot[df_plot["cluster"] == cid]  # Subset rows for cluster cid
    color = cmap(int(cid) % 10)  # Cluster color
    ax_3d.scatter(  # 3D scatter points using plain corridor axes
        sub["hour"],  # X: clock hour (0..23)
        sub["traffic_volume"],  # Y: traffic volume
        sub["weather_severity"],  # Z: weather severity index
        s=10,  # Point size
        alpha=0.35,  # Semi-transparent for depth perception
        color=color,  # Cluster color
        label=f"Cluster {cid}",  # Legend entry
    )  # End 3D scatter

ax_3d.set_title("3D Cluster View: Hour x Traffic Volume x Weather Severity (k=5)")  # 3D plot title
ax_3d.set_xlabel("Hour (0–23)")  # X axis label
ax_3d.set_ylabel("Traffic Volume")  # Y axis label
ax_3d.set_zlabel("Weather Severity")  # Z axis label
ax_3d.set_xticks(range(0, 24, 4))  # Clean 4-hour ticks
ax_3d.view_init(elev=22, azim=-55)  # Balanced viewing angle
ax_3d.legend(title="Cluster", markerscale=2.0, loc="best", frameon=True)  # Legend

plt.tight_layout()  # Fit layout
plt.show()  # Render 3D plot

display(cluster_profile)  # Show cluster summary table for plain-language interpretation


# In[6]:


# p3t2_kmeans_cell5_full_profile_and_clear_viz  # Code box name for full k=5 cluster profile table, heatmap, and hourly lines
import matplotlib.pyplot as plt  # Plotting library for cluster profile heatmap and hourly trend lines
import numpy as np  # Numerical array operations
import pandas as pd  # DataFrame manipulation and normalization

logger.info("=== [P3T2 | KMEANS | CELL 5] Full Cluster Profile Table & Clear Regime Visuals Started ===")  # Log start

# 1. Re-verify cluster_profile exists (recomputes cleanly from df_clustered if needed)
if "cluster_profile" not in globals():  # Guard in case Cell 5 is run standalone
    agg_spec = {  # Readable corridor summary aggregations per cluster
        "rows": ("cluster", "count"),  # Row count per cluster
        "share_pct": ("cluster", lambda s: len(s) / len(df_clustered) * 100.0),  # Share of dataset (%)
        "mean_hour": ("hour", "mean"),  # Average clock hour (0..23)
        "median_hour": ("hour", "median"),  # Median clock hour (0..23)
        "mean_traffic_vol": ("traffic_volume", "mean"),  # Average traffic volume
        "median_traffic_vol": ("traffic_volume", "median"),  # Median traffic volume
        "mean_weather_sev": ("weather_severity", "mean"),  # Average weather severity
        "weekend_pct": ("is_weekend", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0),  # Weekend share (%)
    }  # End agg_spec
    if "high_risk" in df_clustered.columns:  # Add high_risk rate if present
        agg_spec["high_risk_pct"] = ("high_risk", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0)  # High-risk %
    if "weather_main" in df_clustered.columns:  # Add dominant weather condition if present
        agg_spec["top_weather"] = ("weather_main", lambda s: s.astype(str).mode().iloc[0] if not s.mode().empty else "N/A")  # Mode weather

    cluster_profile = df_clustered.groupby("cluster", as_index=True).agg(**agg_spec)  # Build summary DataFrame
    for col in ["share_pct", "mean_hour", "median_hour", "mean_traffic_vol", "median_traffic_vol", "mean_weather_sev", "weekend_pct", "high_risk_pct"]:  # Round numeric columns
        if col in cluster_profile.columns:  # Check column existence
            cluster_profile[col] = cluster_profile[col].round(2)  # Round to 2 decimals

# Print full plain-text table in console output so Cluster 0..4 are never truncated horizontally/vertically
pd.set_option("display.max_columns", None)  # Show all columns without truncation
pd.set_option("display.width", 1000)  # Wide console line width
print("\n--- FULL K=5 CLUSTER PROFILE TABLE ---")  # Section header
print(cluster_profile.to_string())  # Print full table including Cluster 0

for cid, r in cluster_profile.iterrows():  # Ensure all clusters (including Cluster 0) are logged to P3T2.log
    hr_str = f" | high_risk={r['high_risk_pct']:.2f}%" if "high_risk_pct" in r else ""  # Optional high_risk metric
    w_str = f" | top_weather={r['top_weather']}" if "top_weather" in r else ""  # Optional top_weather metric
    logger.info(  # Log complete cluster summary line
        "[P3T2 | KMEANS | PROFILE_C%d] rows=%d (%.2f%%) | mean_hr=%.2f (med %.1f) | mean_vol=%.1f (med %.1f) | sev=%.3f | wknd=%.1f%%%s%s",  # Log format
        int(cid), int(r["rows"]), r["share_pct"], r["mean_hour"], r["median_hour"], r["mean_traffic_vol"], r["median_traffic_vol"], r["mean_weather_sev"], r["weekend_pct"], w_str, hr_str,  # Log values
    )  # End log call

# 2. Clear Visual Pair: (Left) Normalized Cluster Regime Heatmap, (Right) Mean Traffic Volume Across Clock Hours (0-23)
num_profile_cols = [c for c in ["mean_hour", "mean_traffic_vol", "mean_weather_sev", "weekend_pct", "high_risk_pct"] if c in cluster_profile.columns]  # Numeric profile columns
heat_raw = cluster_profile[num_profile_cols].astype(float)  # Numeric matrix for heatmap

# Min-max normalize each column across clusters (0..1) so low-scale columns (weather_sev) don't get washed out by traffic_volume
heat_norm = (heat_raw - heat_raw.min()) / (heat_raw.max() - heat_raw.min()).replace(0, 1.0)  # Normalized 0..1 matrix

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))  # Two side-by-side clear regime charts

# Left chart: Heatmap of normalized cluster characteristics with raw values annotated in each cell
im = axes[0].imshow(heat_norm.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)  # Render normalized heatmap
axes[0].set_title("Cluster Regime Heatmap (Normalized Color, Raw Values Shown)")  # Heatmap title
axes[0].set_xticks(range(len(num_profile_cols)))  # X ticks for metrics
axes[0].set_xticklabels(num_profile_cols, rotation=20, ha="right")  # Metric labels
axes[0].set_yticks(range(len(heat_raw.index)))  # Y ticks for clusters
axes[0].set_yticklabels([f"Cluster {int(c)}" for c in heat_raw.index])  # Cluster labels

for i in range(heat_raw.shape[0]):  # Row index (cluster)
    for j in range(heat_raw.shape[1]):  # Column index (metric)
        raw_val = heat_raw.iloc[i, j]  # Raw metric value
        norm_val = heat_norm.iloc[i, j]  # Normalized shade value
        txt_color = "white" if norm_val > 0.55 else "black"  # High-contrast text color
        axes[0].text(j, i, f"{raw_val:.1f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")  # Annotate raw value

cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)  # Colorbar for normalized intensity
cbar.set_label("Relative Intensity (0=Low, 1=High)")  # Colorbar label

# Right chart: Clean line plot of average traffic volume across clock hours (0..23) per cluster
hourly_vol = df_clustered.groupby(["cluster", "hour"])["traffic_volume"].mean().unstack(level=0)  # Cluster x hour mean volume
cmap = plt.get_cmap("tab10")  # Distinct colors per cluster

for cid in sorted(hourly_vol.columns):  # Plot one clean curve per cluster across 0..23 hours
    axes[1].plot(  # Hourly volume curve
        hourly_vol.index,  # X: clock hour (0..23)
        hourly_vol[cid],  # Y: mean traffic volume at that hour
        marker="o",  # Marker per hour
        markersize=4,  # Compact marker size
        linewidth=2,  # Crisp line width
        color=cmap(int(cid) % 10),  # Cluster color
        label=f"Cluster {int(cid)}",  # Legend label
    )  # End plot line

axes[1].set_title("Hourly Traffic Volume Profile by Cluster (0–23h)")  # Right chart title
axes[1].set_xlabel("Hour of Day (0–23)")  # Plain clock-hour axis
axes[1].set_ylabel("Mean Traffic Volume")  # Volume axis
axes[1].set_xticks(range(0, 24, 2))  # Every 2 hours
axes[1].grid(True, alpha=0.3)  # Light grid
axes[1].legend(title="Cluster", loc="best", frameon=True)  # Legend

plt.tight_layout()  # Prevent label overlap
plt.show()  # Render both charts


# In[7]:


# p3t2_kmeans_cell6_adj_drop_weekend_k4  # Code box name for adjusted K-Means (drop is_weekend, k=4)
import matplotlib.pyplot as plt  # Plotting library for silhouette, heatmap, and hourly volume charts
import numpy as np  # Numerical array operations
import pandas as pd  # DataFrame manipulation and cluster profiling
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Cluster separation metric
from sklearn.preprocessing import StandardScaler  # Feature standardization prior to Euclidean distance

logger.info("=== [P3T2 | KMEANS | CELL 6] Adjusted Run Started: Drop is_weekend, k=4 ===")  # Log start of adjusted run

# 1. Adjusted feature set: cyclical hour (hour_sin, hour_cos) + traffic_volume + weather_severity (no is_weekend)
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Compute cyclical hour columns if missing
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Parse hour as numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine component for midnight continuity
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine component for midnight continuity

adj_feature_cols = [  # Adjusted 4-feature set without is_weekend
    "hour_sin",          # Cyclical hour sine (midnight wrap safe)
    "hour_cos",          # Cyclical hour cosine (midnight wrap safe)
    "traffic_volume",    # Corridor traffic volume
    "weather_severity",  # Numeric weather severity index
]  # End adj_feature_cols

missing_adj = [c for c in adj_feature_cols if c not in df_p3t2.columns]  # Verify required columns exist
if missing_adj:  # Raise clear error if any column is absent
    raise KeyError(f"Missing columns for adjusted K-Means run: {missing_adj}")  # Missing column exception

X_adj_raw = df_p3t2[adj_feature_cols].apply(pd.to_numeric, errors="coerce")  # Coerce selected columns to numeric
valid_adj_mask = np.isfinite(X_adj_raw.to_numpy(dtype=float)).all(axis=1)  # Filter finite rows
dropped_adj_rows = int((~valid_adj_mask).sum())  # Count dropped rows

df_adj_base = df_p3t2.loc[valid_adj_mask].reset_index(drop=True)  # Aligned dataset for profiling
X_adj_unscaled = X_adj_raw.loc[valid_adj_mask].reset_index(drop=True)  # Unscaled feature matrix

# 2. Standardize features with StandardScaler
scaler_adj = StandardScaler()  # Zero-mean, unit-variance scaler
X_adj_scaled = scaler_adj.fit_transform(X_adj_unscaled)  # Fit and transform scaled features

# 3. Fit single K-Means model with k=4, n_init=20, max_iter=300, algorithm="lloyd", random_state=42
ADJ_K = 4  # Reduced cluster count
kmeans_adj = KMeans(  # Single adjusted K-Means model
    n_clusters=ADJ_K,  # 4 clusters
    init="k-means++",  # Smart centroid seeding
    n_init=20,  # 20 initializations for stability
    max_iter=300,  # Maximum iterations per run
    algorithm="lloyd",  # Exact Lloyd algorithm
    random_state=42,  # Fixed seed for reproducibility
)  # End kmeans_adj

adj_labels = kmeans_adj.fit_predict(X_adj_scaled)  # Fit model and get cluster labels
adj_inertia = float(kmeans_adj.inertia_)  # Model inertia (within-cluster SSE)
adj_sil = float(silhouette_score(X_adj_scaled, adj_labels, sample_size=15000, random_state=42))  # Sampled silhouette score
adj_n_iter = int(kmeans_adj.n_iter_)  # Iterations used in best run

df_adj_clustered = df_adj_base.copy()  # Copy base DataFrame
df_adj_clustered["cluster_adj"] = adj_labels  # Attach k=4 cluster labels

logger.info(  # Log adjusted model summary to shared P3T2.log
    "[P3T2 | KMEANS | ADJ_k4_NO_WKND] features=%s | rows=%d (dropped=%d) | inertia=%.2f | silhouette=%.4f | n_iter=%d",  # Log format
    adj_feature_cols, len(df_adj_clustered), dropped_adj_rows, adj_inertia, adj_sil, adj_n_iter,  # Log values
)  # End summary log

# 4. Profile each of the 4 clusters in plain corridor metrics
agg_adj = {  # Readable aggregation spec for k=4 clusters
    "rows": ("cluster_adj", "count"),  # Cluster row count
    "share_pct": ("cluster_adj", lambda s: len(s) / len(df_adj_clustered) * 100.0),  # Share of rows (%)
    "mean_hour": ("hour", "mean"),  # Average clock hour (0..23)
    "median_hour": ("hour", "median"),  # Median clock hour (0..23)
    "mean_traffic_vol": ("traffic_volume", "mean"),  # Average traffic volume
    "median_traffic_vol": ("traffic_volume", "median"),  # Median traffic volume
    "mean_weather_sev": ("weather_severity", "mean"),  # Average weather severity
    "weekend_pct": ("is_weekend", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0) if "is_weekend" in df_adj_clustered.columns else ("hour", lambda s: np.nan),  # Post-hoc weekend % for context
}  # End agg_adj
if "high_risk" in df_adj_clustered.columns:  # Include high_risk rate if present
    agg_adj["high_risk_pct"] = ("high_risk", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0)  # High-risk %
if "weather_main" in df_adj_clustered.columns:  # Include dominant weather category if present
    agg_adj["top_weather"] = ("weather_main", lambda s: s.astype(str).mode().iloc[0] if not s.mode().empty else "N/A")  # Mode weather

profile_adj = df_adj_clustered.groupby("cluster_adj", as_index=True).agg(**agg_adj)  # Build k=4 summary table
for col in ["share_pct", "mean_hour", "median_hour", "mean_traffic_vol", "median_traffic_vol", "mean_weather_sev", "weekend_pct", "high_risk_pct"]:  # Round numeric summary columns
    if col in profile_adj.columns:  # Check existence
        profile_adj[col] = profile_adj[col].round(2)  # Round to 2 decimal places

pd.set_option("display.max_columns", None)  # Display all columns
pd.set_option("display.width", 1000)  # Prevent line wrap
print("\n--- ADJUSTED K=4 CLUSTER PROFILE (NO is_weekend) ---")  # Print header
print(profile_adj.to_string())  # Print full table

for cid, r in profile_adj.iterrows():  # Log each adjusted cluster's profile to P3T2.log
    hr_str = f" | high_risk={r['high_risk_pct']:.2f}%" if "high_risk_pct" in r else ""  # Optional high_risk string
    w_str = f" | top_weather={r['top_weather']}" if "top_weather" in r else ""  # Optional top_weather string
    logger.info(  # Log per-cluster summary
        "[P3T2 | KMEANS | ADJ_C%d] rows=%d (%.2f%%) | mean_hr=%.2f (med %.1f) | mean_vol=%.1f (med %.1f) | sev=%.3f | wknd_posthoc=%.1f%%%s%s",  # Log template
        int(cid), int(r["rows"]), r["share_pct"], r["mean_hour"], r["median_hour"], r["mean_traffic_vol"], r["median_traffic_vol"], r["mean_weather_sev"], r["weekend_pct"], w_str, hr_str,  # Log values
    )  # End log

# 5. Plot side-by-side Heatmap + Hourly Traffic Volume Profile for k=4 (no is_weekend)
heat_cols = [c for c in ["mean_hour", "mean_traffic_vol", "mean_weather_sev", "high_risk_pct"] if c in profile_adj.columns]  # Core numeric columns for heatmap
heat_raw_adj = profile_adj[heat_cols].astype(float)  # Raw numeric matrix
heat_norm_adj = (heat_raw_adj - heat_raw_adj.min()) / (heat_raw_adj.max() - heat_raw_adj.min()).replace(0, 1.0)  # Normalized 0..1 matrix

fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))  # Side-by-side comparison figures

im = axes[0].imshow(heat_norm_adj.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)  # Normalized heatmap
axes[0].set_title(f"Adjusted k=4 Regime Heatmap (Sil={adj_sil:.4f})")  # Left chart title
axes[0].set_xticks(range(len(heat_cols)))  # X ticks
axes[0].set_xticklabels(heat_cols, rotation=20, ha="right")  # X labels
axes[0].set_yticks(range(len(heat_raw_adj.index)))  # Y ticks
axes[0].set_yticklabels([f"Cluster {int(c)}" for c in heat_raw_adj.index])  # Cluster labels

for i in range(heat_raw_adj.shape[0]):  # Annotate raw values inside cells
    for j in range(heat_raw_adj.shape[1]):  # Metric index
        val = heat_raw_adj.iloc[i, j]  # Raw metric value
        nval = heat_norm_adj.iloc[i, j]  # Normalized shade value
        tcol = "white" if nval > 0.55 else "black"  # Contrast text color
        axes[0].text(j, i, f"{val:.1f}", ha="center", va="center", color=tcol, fontsize=9, fontweight="bold")  # Cell label

cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)  # Colorbar
cbar.set_label("Relative Intensity (0=Low, 1=High)")  # Colorbar label

hourly_vol_adj = df_adj_clustered.groupby(["cluster_adj", "hour"])["traffic_volume"].mean().unstack(level=0)  # Hourly volume per cluster
cmap = plt.get_cmap("tab10")  # Distinct palette

for cid in sorted(hourly_vol_adj.columns):  # Plot line for each cluster across 0..23 hours
    axes[1].plot(  # Hourly profile line
        hourly_vol_adj.index,  # X: clock hour (0..23)
        hourly_vol_adj[cid],  # Y: mean traffic volume
        marker="o",  # Marker per hour
        markersize=4,  # Marker size
        linewidth=2,  # Line thickness
        color=cmap(int(cid) % 10),  # Cluster color
        label=f"Cluster {int(cid)}",  # Legend label
    )  # End plot

axes[1].set_title("Hourly Traffic Volume by Cluster (k=4, No is_weekend)")  # Right chart title
axes[1].set_xlabel("Hour of Day (0–23)")  # Clock hour axis
axes[1].set_ylabel("Mean Traffic Volume")  # Traffic volume axis
axes[1].set_xticks(range(0, 24, 2))  # 2-hour tick marks
axes[1].grid(True, alpha=0.3)  # Grid lines
axes[1].legend(title="Cluster", loc="best", frameon=True)  # Legend

plt.tight_layout()  # Fit spacing
plt.show()  # Render charts


# In[8]:


# p3t2_kmeans_cell7_adj_congestion4tier_k4_fixed  # Fixed code box name for K-Means (k=4) with congestion_4tier
import matplotlib.pyplot as plt  # Plotting library for heatmap and hourly congestion profile
import numpy as np  # Numerical array operations
import pandas as pd  # DataFrame manipulation and cluster profiling
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Cluster separation metric
from sklearn.preprocessing import StandardScaler  # Standardization before K-Means

logger.info("=== [P3T2 | KMEANS | CELL 7 FIXED] Adjustment #2: congestion_4tier + k=4 ===")  # Log start

# 1. Ensure cyclical hour features exist
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Compute cyclical hour columns if absent
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Parse hour as numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine encoding for midnight continuity
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine encoding for midnight continuity

c4_feature_cols = ["hour_sin", "hour_cos", "congestion_4tier", "weather_severity"]  # 4-feature set
missing_c4 = [c for c in c4_feature_cols if c not in df_p3t2.columns]  # Verify required columns exist
if missing_c4:  # Raise clear error if any column is missing
    raise KeyError(f"Missing columns for Adjustment #2: {missing_c4}")  # Missing column exception

work_c4 = df_p3t2[c4_feature_cols].copy()  # Copy feature columns safely

# Convert congestion_4tier to numeric; if text labels are present, map in logical order
cong_numeric = pd.to_numeric(work_c4["congestion_4tier"], errors="coerce")  # Try direct numeric conversion
if cong_numeric.notna().sum() == 0:  # Fallback when congestion_4tier holds string/categorical labels
    raw_vals = [str(v).strip() for v in work_c4["congestion_4tier"].dropna().unique()]  # Unique non-null labels
    tier_order = {  # Common ordered congestion tier mappings
        "low": 0, "free flow": 0, "free_flow": 0, "tier 1": 0, "tier_1": 0, "1": 0,
        "moderate": 1, "medium": 1, "tier 2": 1, "tier_2": 1, "2": 1,
        "high": 2, "heavy": 2, "tier 3": 2, "tier_3": 2, "3": 2,
        "severe": 3, "congested": 3, "extreme": 3, "tier 4": 3, "tier_4": 3, "4": 3,
    }  # End tier_order
    mapped = work_c4["congestion_4tier"].astype(str).str.strip().str.lower().map(tier_order)  # Map known labels
    if mapped.notna().sum() > 0:  # Use ordered mapping when matched
        cong_numeric = mapped.astype(float)  # Assign mapped numeric tier
    else:  # Generic factorize fallback preserving sorted unique order
        codes, uniques = pd.factorize(work_c4["congestion_4tier"].astype(str).str.strip(), sort=True)  # Factorize strings
        cong_numeric = pd.Series(np.where(codes >= 0, codes, np.nan), index=work_c4.index, dtype=float)  # Convert invalid to NaN
        logger.warning("[P3T2 | KMEANS | ADJ2_FIX] Factorized congestion_4tier labels: %s", list(uniques))  # Log fallback mapping

work_c4["hour_sin"] = pd.to_numeric(work_c4["hour_sin"], errors="coerce")  # Coerce hour_sin to numeric
work_c4["hour_cos"] = pd.to_numeric(work_c4["hour_cos"], errors="coerce")  # Coerce hour_cos to numeric
work_c4["congestion_4tier"] = cong_numeric  # Assign numeric congestion_4tier
work_c4["weather_severity"] = pd.to_numeric(work_c4["weather_severity"], errors="coerce")  # Coerce weather_severity to numeric

valid_c4_mask = np.isfinite(work_c4.to_numpy(dtype=float)).all(axis=1)  # Filter rows with finite values across all 4 features
dropped_c4_rows = int((~valid_c4_mask).sum())  # Count dropped rows

if int(valid_c4_mask.sum()) == 0:  # Guard against empty matrix before StandardScaler
    raise ValueError(
        f"0 valid rows after numeric coercion. Non-finite counts per col: {np.isnan(work_c4.to_numpy(dtype=float)).sum(axis=0).tolist()} "
        f"| Sample raw congestion_4tier: {df_p3t2['congestion_4tier'].dropna().unique()[:10].tolist()}"
    )  # Informative diagnostic error

df_c4_clustered = df_p3t2.loc[valid_c4_mask].reset_index(drop=True).copy()  # Aligned DataFrame for profiling
df_c4_clustered["cong_tier_num"] = work_c4.loc[valid_c4_mask, "congestion_4tier"].to_numpy(dtype=float)  # Numeric tier for stats/plots
X_c4_unscaled = work_c4.loc[valid_c4_mask].reset_index(drop=True)  # Unscaled feature matrix

# 2. Standardize features with StandardScaler
scaler_c4 = StandardScaler()  # Zero-mean, unit-variance scaler
X_c4_scaled = scaler_c4.fit_transform(X_c4_unscaled)  # Fit and transform scaled features

# 3. Fit single K-Means model with k=4, n_init=20, max_iter=300, algorithm="lloyd", random_state=42
kmeans_c4 = KMeans(  # Single K-Means model for Adjustment #2
    n_clusters=4,  # 4 clusters
    init="k-means++",  # Smart centroid seeding
    n_init=20,  # 20 initializations for stability
    max_iter=300,  # Maximum iterations per initialization
    algorithm="lloyd",  # Exact Lloyd algorithm
    random_state=42,  # Fixed seed for reproducibility
)  # End kmeans_c4

c4_labels = kmeans_c4.fit_predict(X_c4_scaled)  # Fit model and predict cluster labels
c4_inertia = float(kmeans_c4.inertia_)  # Model inertia
c4_sil = float(silhouette_score(X_c4_scaled, c4_labels, sample_size=15000, random_state=42))  # Sampled silhouette score
df_c4_clustered["cluster_c4"] = c4_labels  # Attach cluster labels

logger.info(  # Log run summary to shared P3T2.log
    "[P3T2 | KMEANS | ADJ2_CONG4_k4] rows=%d (dropped=%d) | inertia=%.2f | silhouette=%.4f | n_iter=%d",  # Log template
    len(df_c4_clustered), dropped_c4_rows, c4_inertia, c4_sil, int(kmeans_c4.n_iter_),  # Log values
)  # End summary log

# 4. Build plain-English cluster summary table
agg_c4 = {  # Readable aggregation spec for k=4 clusters
    "rows": ("cluster_c4", "count"),  # Number of rows per cluster
    "share_pct": ("cluster_c4", lambda s: len(s) / len(df_c4_clustered) * 100.0),  # Share of dataset (%)
    "mean_hour": ("hour", "mean"),  # Average clock hour (0..23)
    "median_hour": ("hour", "median"),  # Median clock hour (0..23)
    "mean_cong_tier": ("cong_tier_num", "mean"),  # Average numeric congestion tier
    "mean_traffic_vol": ("traffic_volume", "mean") if "traffic_volume" in df_c4_clustered.columns else ("hour", lambda s: np.nan),  # Post-hoc mean traffic volume
    "mean_weather_sev": ("weather_severity", "mean"),  # Average weather severity
}  # End agg_c4
if "high_risk" in df_c4_clustered.columns:  # Include high_risk rate when available
    agg_c4["high_risk_pct"] = ("high_risk", lambda s: pd.to_numeric(s, errors="coerce").mean() * 100.0)  # High-risk %
if "weather_main" in df_c4_clustered.columns:  # Include top weather condition when available
    agg_c4["top_weather"] = ("weather_main", lambda s: s.astype(str).mode().iloc[0] if not s.mode().empty else "N/A")  # Mode weather

profile_c4 = df_c4_clustered.groupby("cluster_c4", as_index=True).agg(**agg_c4)  # Build summary DataFrame
for col in ["share_pct", "mean_hour", "median_hour", "mean_cong_tier", "mean_traffic_vol", "mean_weather_sev", "high_risk_pct"]:  # Round numeric columns
    if col in profile_c4.columns:  # Check existence
        profile_c4[col] = profile_c4[col].round(2)  # Round to 2 decimal places

pd.set_option("display.max_columns", None)  # Display all columns
pd.set_option("display.width", 1000)  # Prevent line wrap
print("\n--- ADJUSTMENT #2 K=4 CLUSTER PROFILE (congestion_4tier) ---")  # Section header
print(profile_c4.to_string())  # Print full summary table

for cid, r in profile_c4.iterrows():  # Log each cluster's plain-language profile to P3T2.log
    hr_str = f" | high_risk={r['high_risk_pct']:.2f}%" if "high_risk_pct" in r else ""  # Optional high-risk string
    w_str = f" | top_weather={r['top_weather']}" if "top_weather" in r else ""  # Optional top-weather string
    logger.info(  # Log per-cluster summary line
        "[P3T2 | KMEANS | ADJ2_C%d] rows=%d (%.2f%%) | mean_hr=%.2f (med %.1f) | cong4=%.2f | vol_posthoc=%.1f | sev=%.3f%s%s",  # Log template
        int(cid), int(r["rows"]), r["share_pct"], r["mean_hour"], r["median_hour"], r["mean_cong_tier"], r["mean_traffic_vol"], r["mean_weather_sev"], w_str, hr_str,  # Log values
    )  # End log call

# 5. Plot side-by-side Heatmap + Hourly Congestion Tier Profile (0-23h)
heat_c4_cols = [c for c in ["mean_hour", "mean_cong_tier", "mean_traffic_vol", "mean_weather_sev", "high_risk_pct"] if c in profile_c4.columns]  # Numeric columns for heatmap
heat_c4_raw = profile_c4[heat_c4_cols].astype(float)  # Raw numeric matrix
heat_c4_norm = (heat_c4_raw - heat_c4_raw.min()) / (heat_c4_raw.max() - heat_c4_raw.min()).replace(0, 1.0)  # Normalized 0..1 matrix

fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))  # Side-by-side diagnostic figures

im = axes[0].imshow(heat_c4_norm.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)  # Normalized heatmap
axes[0].set_title(f"Adj #2 Regime Heatmap (k=4, Sil={c4_sil:.4f})")  # Left chart title
axes[0].set_xticks(range(len(heat_c4_cols)))  # X ticks
axes[0].set_xticklabels(heat_c4_cols, rotation=20, ha="right")  # X labels
axes[0].set_yticks(range(len(heat_c4_raw.index)))  # Y ticks
axes[0].set_yticklabels([f"Cluster {int(c)}" for c in heat_c4_raw.index])  # Cluster labels

for i in range(heat_c4_raw.shape[0]):  # Annotate raw values inside heatmap cells
    for j in range(heat_c4_raw.shape[1]):  # Metric column index
        val = heat_c4_raw.iloc[i, j]  # Raw metric value
        nval = heat_c4_norm.iloc[i, j]  # Normalized shade value
        tcol = "white" if nval > 0.55 else "black"  # High-contrast text color
        axes[0].text(j, i, f"{val:.1f}", ha="center", va="center", color=tcol, fontsize=9, fontweight="bold")  # Annotate cell

cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)  # Colorbar
cbar.set_label("Relative Intensity (0=Low, 1=High)")  # Colorbar label

hourly_cong_c4 = df_c4_clustered.groupby(["cluster_c4", "hour"])["cong_tier_num"].mean().unstack(level=0)  # Cluster x hour mean congestion tier
cmap = plt.get_cmap("tab10")  # Distinct colors per cluster

for cid in sorted(hourly_cong_c4.columns):  # Plot hourly congestion tier line per cluster
    axes[1].plot(  # Hourly congestion curve
        hourly_cong_c4.index,  # X: clock hour (0..23)
        hourly_cong_c4[cid],  # Y: mean cong_tier_num at that hour
        marker="o",  # Marker per hour
        markersize=4,  # Marker size
        linewidth=2,  # Line width
        color=cmap(int(cid) % 10),  # Cluster color
        label=f"Cluster {int(cid)}",  # Legend label
    )  # End plot

axes[1].set_title("Hourly Congestion Tier by Cluster (k=4, 0–23h)")  # Right chart title
axes[1].set_xlabel("Hour of Day (0–23)")  # Plain clock-hour axis
axes[1].set_ylabel("Mean Congestion Tier")  # Congestion tier axis
axes[1].set_xticks(range(0, 24, 2))  # Every 2 hours
axes[1].grid(True, alpha=0.3)  # Light grid
axes[1].legend(title="Cluster", loc="best", frameon=True)  # Legend

plt.tight_layout()  # Adjust layout
plt.show()  # Render charts


# In[10]:


# p3t2_kmeans_cell9_compare_chron_m1_m3_scatter  # Code box name for chronological Model 1 (k=5) vs Model 3 (k=4) dot plots
import matplotlib.pyplot as plt  # Plotting library for side-by-side dot plots
import numpy as np  # Numerical array operations and horizontal jitter
import pandas as pd  # DataFrame manipulation
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Silhouette score evaluation
from sklearn.preprocessing import StandardScaler  # Feature standardization

logger.info("=== [P3T2 | KMEANS | CELL 9] Comparing Chronological Model 1 (k=5) vs Model 3 (k=4) via Dot Plots ===")  # Log start

# 1. Ensure cyclical hour features exist on df_p3t2
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Compute hour_sin/hour_cos if missing
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Coerce hour to numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine of hour
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine of hour

m1_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]  # Model 1 (k=5) features
m3_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity"]  # Model 3 (k=4, no is_weekend) features

required_cols = sorted(set(m1_features + m3_features + ["hour", "traffic_volume"]))  # All needed columns
missing_cols = [c for c in required_cols if c not in df_p3t2.columns]  # Verify columns exist
if missing_cols:  # Raise clear error if any column is absent
    raise KeyError(f"Missing required columns: {missing_cols}")  # Missing column exception

X1_raw = df_p3t2[m1_features].apply(pd.to_numeric, errors="coerce")  # Model 1 numeric feature matrix
X3_raw = df_p3t2[m3_features].apply(pd.to_numeric, errors="coerce")  # Model 3 numeric feature matrix
hr_raw = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Clock hour (0..23)

valid_mask = (  # Keep rows valid for both Model 1 and Model 3
    np.isfinite(X1_raw.to_numpy(dtype=float)).all(axis=1)
    & np.isfinite(X3_raw.to_numpy(dtype=float)).all(axis=1)
    & np.isfinite(hr_raw.to_numpy(dtype=float))
)  # End valid_mask

df_plot = df_p3t2.loc[valid_mask].reset_index(drop=True).copy()  # Aligned DataFrame
df_plot["hour_num"] = hr_raw.loc[valid_mask].to_numpy(dtype=float)  # Numeric clock hour
df_plot["vol_num"] = pd.to_numeric(df_plot["traffic_volume"], errors="coerce")  # Numeric traffic volume

# 2. Standardize and fit Chronological Model 1 (k=5, with is_weekend)
scaler_m1 = StandardScaler()  # Standardizer for Model 1
X1_scaled = scaler_m1.fit_transform(X1_raw.loc[valid_mask])  # Scaled Model 1 matrix
km_m1 = KMeans(n_clusters=5, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 1
labels_m1 = km_m1.fit_predict(X1_scaled)  # Model 1 cluster labels
sil_m1 = float(silhouette_score(X1_scaled, labels_m1, sample_size=15000, random_state=42))  # Model 1 silhouette

# 3. Standardize and fit Chronological Model 3 (k=4, drop is_weekend)
scaler_m3 = StandardScaler()  # Standardizer for Model 3
X3_scaled = scaler_m3.fit_transform(X3_raw.loc[valid_mask])  # Scaled Model 3 matrix
km_m3 = KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 3
labels_m3 = km_m3.fit_predict(X3_scaled)  # Model 3 cluster labels
sil_m3 = float(silhouette_score(X3_scaled, labels_m3, sample_size=15000, random_state=42))  # Model 3 silhouette

df_plot["cluster_m1"] = labels_m1  # Attach Model 1 labels
df_plot["cluster_m3"] = labels_m3  # Attach Model 3 labels

logger.info(  # Log chronological Model 1 vs Model 3 comparison to P3T2.log
    "[P3T2 | KMEANS | CHRON_M1_VS_M3] rows=%d | M1(k=5, w/ wknd): inertia=%.2f, sil=%.4f, n_iter=%d | M3(k=4, no wknd): inertia=%.2f, sil=%.4f, n_iter=%d",  # Log format
    len(df_plot), float(km_m1.inertia_), sil_m1, int(km_m1.n_iter_), float(km_m3.inertia_), sil_m3, int(km_m3.n_iter_),  # Log values
)  # End log

# 4. Side-by-side dot plots: Traffic Volume vs. Hour of Day (colored by cluster, dots only)
rng = np.random.default_rng(42)  # Reproducible small horizontal jitter per hour bin
x_dots = df_plot["hour_num"].to_numpy(dtype=float) + rng.uniform(-0.22, 0.22, size=len(df_plot))  # Jittered hour x
y_dots = df_plot["vol_num"].to_numpy(dtype=float)  # Traffic volume y

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), sharey=True)  # Side-by-side subplots with shared y-axis
cmap = plt.get_cmap("tab10")  # Distinct palette per cluster

# Left: Model 1 (k=5, with is_weekend)
for cid in sorted(df_plot["cluster_m1"].unique()):  # Plot colored dots per cluster
    mask = df_plot["cluster_m1"].to_numpy() == cid  # Cluster mask
    axes[0].scatter(  # Scatter dots only
        x_dots[mask],  # Hour of day
        y_dots[mask],  # Traffic volume
        s=8,  # Dot size
        alpha=0.22,  # Dot transparency
        color=cmap(int(cid) % 10),  # Cluster color
        label=f"Cluster {int(cid)} (n={mask.sum():,})",  # Legend label
        edgecolors="none",  # Clean edges
    )  # End scatter

axes[0].set_title(f"Model 1: k=5 (with is_weekend) — Sil: {sil_m1:.4f}")  # Left title
axes[0].set_xlabel("Hour of Day (0–23)")  # X label
axes[0].set_ylabel("Traffic Volume")  # Y label
axes[0].set_xticks(range(0, 24, 2))  # Every 2 hours
axes[0].grid(True, alpha=0.25)  # Subtle grid
leg1 = axes[0].legend(title="Model 1 Clusters", loc="upper left", frameon=True, markerscale=2.5)  # Legend
for lh in leg1.legend_handles:  # Opaque legend markers
    lh.set_alpha(1.0)  # Full opacity

# Right: Model 3 (k=4, no is_weekend)
for cid in sorted(df_plot["cluster_m3"].unique()):  # Plot colored dots per cluster
    mask = df_plot["cluster_m3"].to_numpy() == cid  # Cluster mask
    axes[1].scatter(  # Scatter dots only
        x_dots[mask],  # Hour of day
        y_dots[mask],  # Traffic volume
        s=8,  # Dot size
        alpha=0.22,  # Dot transparency
        color=cmap(int(cid) % 10),  # Cluster color
        label=f"Cluster {int(cid)} (n={mask.sum():,})",  # Legend label
        edgecolors="none",  # Clean edges
    )  # End scatter

axes[1].set_title(f"Model 3: k=4 (no is_weekend) — Sil: {sil_m3:.4f}")  # Right title
axes[1].set_xlabel("Hour of Day (0–23)")  # X label
axes[1].set_xticks(range(0, 24, 2))  # Every 2 hours
axes[1].grid(True, alpha=0.25)  # Subtle grid
leg2 = axes[1].legend(title="Model 3 Clusters", loc="upper left", frameon=True, markerscale=2.5)  # Legend
for lh in leg2.legend_handles:  # Opaque legend markers
    lh.set_alpha(1.0)  # Full opacity

plt.suptitle("Traffic Volume vs. Hour of Day: Model 1 (k=5) vs. Model 3 (k=4)", fontsize=13, fontweight="bold")  # Main title
plt.tight_layout()  # Fit spacing
plt.show()  # Render side-by-side dot plots


# In[11]:


# p3t2_kmeans_cell10_compare_m5_m3_m1_scatter_k_asc  # Code box name for Model 5 (k=3) -> Model 3 (k=4) -> Model 1 (k=5)
import matplotlib.pyplot as plt  # Plotting library for side-by-side dot plots
import numpy as np  # Numerical array operations and horizontal jitter
import pandas as pd  # DataFrame manipulation
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Silhouette score evaluation
from sklearn.preprocessing import StandardScaler  # Feature standardization

logger.info("=== [P3T2 | KMEANS | CELL 10] Plotting Model 5 (k=3) -> Model 3 (k=4) -> Model 1 (k=5) ===")  # Log start

# 1. Ensure cyclical hour columns exist on df_p3t2
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Create cyclical hour encoding if absent
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Coerce hour to numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine of hour
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine of hour

m1_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]  # Model 1 (k=5, with is_weekend)
m3_m5_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity"]  # Model 3 & Model 5 (no is_weekend)

required_cols = sorted(set(m1_features + m3_m5_features + ["hour", "traffic_volume"]))  # All required columns
missing_cols = [c for c in required_cols if c not in df_p3t2.columns]  # Verify columns exist
if missing_cols:  # Raise clear error if any column is absent
    raise KeyError(f"Missing required columns: {missing_cols}")  # Missing column exception

X1_raw = df_p3t2[m1_features].apply(pd.to_numeric, errors="coerce")  # Model 1 raw features
X35_raw = df_p3t2[m3_m5_features].apply(pd.to_numeric, errors="coerce")  # Model 3 & Model 5 raw features
hr_raw = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Clock hour (0..23)

valid_mask = (  # Keep rows valid across all three models
    np.isfinite(X1_raw.to_numpy(dtype=float)).all(axis=1)
    & np.isfinite(X35_raw.to_numpy(dtype=float)).all(axis=1)
    & np.isfinite(hr_raw.to_numpy(dtype=float))
)  # End valid_mask

df_plot = df_p3t2.loc[valid_mask].reset_index(drop=True).copy()  # Aligned DataFrame
df_plot["hour_num"] = hr_raw.loc[valid_mask].to_numpy(dtype=float)  # Numeric hour (0..23)
df_plot["vol_num"] = pd.to_numeric(df_plot["traffic_volume"], errors="coerce")  # Numeric traffic volume

# 2. Fit Model 5 (k=3, no is_weekend) and Model 3 (k=4, no is_weekend) on shared scaled features
scaler_m35 = StandardScaler()  # Standardizer for 4-feature space (no is_weekend)
X35_scaled = scaler_m35.fit_transform(X35_raw.loc[valid_mask])  # Scaled 4-feature matrix

km_m5 = KMeans(n_clusters=3, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 5 (k=3)
labels_m5 = km_m5.fit_predict(X35_scaled)  # Model 5 labels
sil_m5 = float(silhouette_score(X35_scaled, labels_m5, sample_size=15000, random_state=42))  # Model 5 silhouette

km_m3 = KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 3 (k=4)
labels_m3 = km_m3.fit_predict(X35_scaled)  # Model 3 labels
sil_m3 = float(silhouette_score(X35_scaled, labels_m3, sample_size=15000, random_state=42))  # Model 3 silhouette

# 3. Fit Model 1 (k=5, with is_weekend)
scaler_m1 = StandardScaler()  # Standardizer for Model 1
X1_scaled = scaler_m1.fit_transform(X1_raw.loc[valid_mask])  # Scaled Model 1 matrix
km_m1 = KMeans(n_clusters=5, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 1 (k=5)
labels_m1 = km_m1.fit_predict(X1_scaled)  # Model 1 labels
sil_m1 = float(silhouette_score(X1_scaled, labels_m1, sample_size=15000, random_state=42))  # Model 1 silhouette

df_plot["cluster_m5"] = labels_m5  # Store Model 5 labels
df_plot["cluster_m3"] = labels_m3  # Store Model 3 labels
df_plot["cluster_m1"] = labels_m1  # Store Model 1 labels

logger.info(  # Log metrics in left-to-right order (Model 5 -> Model 3 -> Model 1)
    "[P3T2 | KMEANS | M5_M3_M1] rows=%d | M5(k=3,no wknd): sil=%.4f, inertia=%.2f | M3(k=4,no wknd): sil=%.4f, inertia=%.2f | M1(k=5,w/wknd): sil=%.4f, inertia=%.2f",  # Log format
    len(df_plot), sil_m5, float(km_m5.inertia_), sil_m3, float(km_m3.inertia_), sil_m1, float(km_m1.inertia_),  # Log values
)  # End log

# 4. Side-by-side dot scatter plots ordered by increasing k: Model 5 (left) -> Model 3 (middle) -> Model 1 (right)
rng = np.random.default_rng(42)  # Reproducible subtle horizontal jitter per hour bin
x_dots = df_plot["hour_num"].to_numpy(dtype=float) + rng.uniform(-0.22, 0.22, size=len(df_plot))  # Jittered hour x
y_dots = df_plot["vol_num"].to_numpy(dtype=float)  # Traffic volume y

fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)  # Three side-by-side panels sharing y-axis
cmap = plt.get_cmap("tab10")  # Distinct palette per cluster

panels = [  # Left to right: k=3 -> k=4 -> k=5
    ("cluster_m5", f"Model 5: k=3 (no is_weekend)\nSil: {sil_m5:.4f} | Inertia: {km_m5.inertia_:,.0f}", "Model 5"),
    ("cluster_m3", f"Model 3: k=4 (no is_weekend)\nSil: {sil_m3:.4f} | Inertia: {km_m3.inertia_:,.0f}", "Model 3"),
    ("cluster_m1", f"Model 1: k=5 (with is_weekend)\nSil: {sil_m1:.4f} | Inertia: {km_m1.inertia_:,.0f}", "Model 1"),
]  # End panels

for ax, (col_name, title_str, leg_title) in zip(axes, panels):  # Render each model as colored dots
    for cid in sorted(df_plot[col_name].unique()):  # Scatter dots per cluster ID
        mask = df_plot[col_name].to_numpy() == cid  # Boolean mask for current cluster
        ax.scatter(  # Dot scatter only (no connecting lines)
            x_dots[mask],  # Time of day (hour 0..23)
            y_dots[mask],  # Traffic volume
            s=8,  # Compact dot marker size
            alpha=0.22,  # Semi-transparent for density visibility
            color=cmap(int(cid) % 10),  # Cluster color
            label=f"C{int(cid)} (n={mask.sum():,})",  # Cluster count in legend
            edgecolors="none",  # Clean dot markers
        )  # End scatter
    ax.set_title(title_str)  # Panel title with metrics
    ax.set_xlabel("Hour of Day (0–23)")  # Plain clock-hour x-axis
    ax.set_xticks(range(0, 24, 2))  # Tick every 2 hours
    ax.grid(True, alpha=0.25)  # Subtle background grid
    leg = ax.legend(title=leg_title, loc="upper left", frameon=True, markerscale=2.5)  # Cluster legend
    for lh in leg.legend_handles:  # Make legend markers fully opaque
        lh.set_alpha(1.0)  # Full opacity

axes[0].set_ylabel("Traffic Volume")  # Shared y-axis label on leftmost panel
plt.suptitle("Traffic Volume vs. Hour of Day (k Increasing Left to Right): Model 5 (k=3) → Model 3 (k=4) → Model 1 (k=5)", fontsize=13, fontweight="bold")  # Main title
plt.tight_layout()  # Adjust subplot spacing
plt.show()  # Display side-by-side dot plots


# In[12]:


# p3t2_kmeans_cell11_compare_m5_m3_m1_weather_vs_traffic_dots  # Code box name for weather vs. traffic dot comparison
import matplotlib.pyplot as plt  # Plotting library for side-by-side dot plots
import numpy as np  # Numerical array operations and subtle jitter
import pandas as pd  # DataFrame manipulation
from sklearn.cluster import KMeans  # K-Means clustering estimator
from sklearn.metrics import silhouette_score  # Silhouette score evaluation
from sklearn.preprocessing import StandardScaler  # Feature standardization

logger.info("=== [P3T2 | KMEANS | CELL 11] Weather vs. Traffic Volume Dots: Model 5 (k=3) -> Model 3 (k=4) -> Model 1 (k=5) ===")  # Log start

# 1. Ensure cyclical hour features exist on df_p3t2
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Create cyclical hour encoding if absent
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Coerce hour to numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine of hour
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine of hour

m1_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]  # Model 1 (k=5, with is_weekend)
m3_m5_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity"]  # Model 3 & Model 5 (no is_weekend)

required_cols = sorted(set(m1_features + m3_m5_features + ["traffic_volume", "weather_severity"]))  # Required columns
missing_cols = [c for c in required_cols if c not in df_p3t2.columns]  # Check missing columns
if missing_cols:  # Raise clear error if any required column is absent
    raise KeyError(f"Missing required columns: {missing_cols}")  # Missing column exception

X1_raw = df_p3t2[m1_features].apply(pd.to_numeric, errors="coerce")  # Model 1 raw features
X35_raw = df_p3t2[m3_m5_features].apply(pd.to_numeric, errors="coerce")  # Model 3 & Model 5 raw features

valid_mask = (  # Keep rows with finite values across all relevant features
    np.isfinite(X1_raw.to_numpy(dtype=float)).all(axis=1)
    & np.isfinite(X35_raw.to_numpy(dtype=float)).all(axis=1)
)  # End valid_mask

df_plot = df_p3t2.loc[valid_mask].reset_index(drop=True).copy()  # Aligned DataFrame
df_plot["weather_num"] = pd.to_numeric(df_plot["weather_severity"], errors="coerce")  # Numeric weather severity
df_plot["vol_num"] = pd.to_numeric(df_plot["traffic_volume"], errors="coerce")  # Numeric traffic volume

# 2. Fit Model 5 (k=3, no is_weekend) and Model 3 (k=4, no is_weekend) on shared scaled features
scaler_m35 = StandardScaler()  # Standardizer for 4-feature space (no is_weekend)
X35_scaled = scaler_m35.fit_transform(X35_raw.loc[valid_mask])  # Scaled 4-feature matrix

km_m5 = KMeans(n_clusters=3, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 5 (k=3)
labels_m5 = km_m5.fit_predict(X35_scaled)  # Model 5 labels
sil_m5 = float(silhouette_score(X35_scaled, labels_m5, sample_size=15000, random_state=42))  # Model 5 silhouette

km_m3 = KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 3 (k=4)
labels_m3 = km_m3.fit_predict(X35_scaled)  # Model 3 labels
sil_m3 = float(silhouette_score(X35_scaled, labels_m3, sample_size=15000, random_state=42))  # Model 3 silhouette

# 3. Fit Model 1 (k=5, with is_weekend)
scaler_m1 = StandardScaler()  # Standardizer for Model 1
X1_scaled = scaler_m1.fit_transform(X1_raw.loc[valid_mask])  # Scaled Model 1 matrix
km_m1 = KMeans(n_clusters=5, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Model 1 (k=5)
labels_m1 = km_m1.fit_predict(X1_scaled)  # Model 1 labels
sil_m1 = float(silhouette_score(X1_scaled, labels_m1, sample_size=15000, random_state=42))  # Model 1 silhouette

df_plot["cluster_m5"] = labels_m5  # Store Model 5 labels
df_plot["cluster_m3"] = labels_m3  # Store Model 3 labels
df_plot["cluster_m1"] = labels_m1  # Store Model 1 labels

logger.info(  # Log run metrics in left-to-right order (Model 5 -> Model 3 -> Model 1)
    "[P3T2 | KMEANS | WTHR_VOL_M5_M3_M1] rows=%d | M5(k=3): sil=%.4f, inertia=%.2f | M3(k=4): sil=%.4f, inertia=%.2f | M1(k=5): sil=%.4f, inertia=%.2f",  # Log template
    len(df_plot), sil_m5, float(km_m5.inertia_), sil_m3, float(km_m3.inertia_), sil_m1, float(km_m1.inertia_),  # Log values
)  # End log

# 4. Side-by-side dot scatter plots: Traffic Volume vs. Weather Severity (left to right: k=3 -> k=4 -> k=5)
rng = np.random.default_rng(42)  # Reproducible small horizontal jitter so discrete weather levels don't over-stack
x_dots = df_plot["weather_num"].to_numpy(dtype=float) + rng.uniform(-0.08, 0.08, size=len(df_plot))  # Jittered weather severity x
y_dots = df_plot["vol_num"].to_numpy(dtype=float)  # Traffic volume y

fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)  # Three side-by-side panels sharing y-axis
cmap = plt.get_cmap("tab10")  # Distinct color per cluster

panels = [  # Left to right order: Model 5 -> Model 3 -> Model 1
    ("cluster_m5", f"Model 5: k=3 (no is_weekend)\nSil: {sil_m5:.4f} | Inertia: {km_m5.inertia_:,.0f}", "Model 5"),
    ("cluster_m3", f"Model 3: k=4 (no is_weekend)\nSil: {sil_m3:.4f} | Inertia: {km_m3.inertia_:,.0f}", "Model 3"),
    ("cluster_m1", f"Model 1: k=5 (with is_weekend)\nSil: {sil_m1:.4f} | Inertia: {km_m1.inertia_:,.0f}", "Model 1"),
]  # End panels

for ax, (col_name, title_str, leg_title) in zip(axes, panels):  # Render dots only for each model
    for cid in sorted(df_plot[col_name].unique()):  # Scatter dots per cluster
        mask = df_plot[col_name].to_numpy() == cid  # Cluster mask
        ax.scatter(  # Dot scatter only (no lines)
            x_dots[mask],  # Weather severity
            y_dots[mask],  # Traffic volume
            s=8,  # Compact marker size
            alpha=0.22,  # Semi-transparent for density
            color=cmap(int(cid) % 10),  # Cluster color
            label=f"C{int(cid)} (n={mask.sum():,})",  # Legend label
            edgecolors="none",  # Clean edges
        )  # End scatter
    ax.set_title(title_str)  # Panel title
    ax.set_xlabel("Weather Severity")  # X-axis label
    ax.grid(True, alpha=0.25)  # Subtle background grid
    leg = ax.legend(title=leg_title, loc="upper right", frameon=True, markerscale=2.5)  # Cluster legend
    for lh in leg.legend_handles:  # Opaque legend dots
        lh.set_alpha(1.0)  # Full opacity

axes[0].set_ylabel("Traffic Volume")  # Shared y-axis label on left plot
plt.suptitle("Traffic Volume vs. Weather Severity by Cluster (Dots Only): Model 5 (k=3) → Model 3 (k=4) → Model 1 (k=5)", fontsize=13, fontweight="bold")  # Main title
plt.tight_layout()  # Adjust spacing
plt.show()  # Render side-by-side dot plots


# In[14]:


# p3t2_kmeans_cell13_compare_m5_m3_m1_heatmaps_clean  # Clean 3-panel feature-vs-feature heatmaps without colorbar
import matplotlib.pyplot as plt  # Plotting library for side-by-side heatmaps
import numpy as np  # Numerical array operations
import pandas as pd  # DataFrame manipulation
from sklearn.cluster import KMeans  # K-Means estimator
from sklearn.preprocessing import StandardScaler  # Feature standardization

logger.info("=== [P3T2 | KMEANS | CELL 13] Clean Feature Heatmaps: Model 5 (k=3) -> Model 3 (k=4) -> Model 1 (k=5) ===")  # Log start

# 1. Ensure cyclical hour columns exist on df_p3t2
if "hour_sin" not in df_p3t2.columns or "hour_cos" not in df_p3t2.columns:  # Create cyclical hour features if missing
    h_num = pd.to_numeric(df_p3t2["hour"], errors="coerce")  # Coerce hour to numeric
    df_p3t2["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)  # Sine of hour
    df_p3t2["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)  # Cosine of hour

m5_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity"]  # Model 5 (k=3, no is_weekend)
m3_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity"]  # Model 3 (k=4, no is_weekend)
m1_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]  # Model 1 (k=5, with is_weekend)

required_cols = sorted(set(m5_features + m3_features + m1_features))  # Required columns
missing_cols = [c for c in required_cols if c not in df_p3t2.columns]  # Check missing columns
if missing_cols:  # Raise clear error if any column is absent
    raise KeyError(f"Missing required columns: {missing_cols}")  # Missing column exception

X1_raw = df_p3t2[m1_features].apply(pd.to_numeric, errors="coerce")  # Numeric feature matrix
valid_mask = np.isfinite(X1_raw.to_numpy(dtype=float)).all(axis=1)  # Finite rows mask
df_valid = X1_raw.loc[valid_mask].reset_index(drop=True).copy()  # Clean numeric DataFrame


def fit_and_within_cluster_corr(df_in: pd.DataFrame, feats: list[str], k: int) -> tuple[pd.DataFrame, str, float]:
    """Fit K-Means on scaled features and return weighted mean within-cluster Pearson correlation matrix."""
    scaler = StandardScaler()  # Standardize features before clustering
    X_scaled = scaler.fit_transform(df_in[feats])  # Scaled feature matrix
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=300, algorithm="lloyd", random_state=42)  # Fit K-Means
    labels = km.fit_predict(X_scaled)  # Cluster labels

    corr_sum = np.zeros((len(feats), len(feats)), dtype=float)  # Weighted correlation accumulator
    weight_sum = 0.0  # Total row weight
    for cid in np.unique(labels):  # Iterate clusters
        sub = df_in.loc[labels == cid, feats]  # Subset for cluster cid
        if len(sub) > 2:  # Ensure enough observations for correlation
            c_mat = sub.corr(method="pearson").to_numpy(dtype=float)  # Pearson correlation matrix
            c_mat = np.nan_to_num(c_mat, nan=0.0)  # Zero out constant-feature correlations if any
            w = float(len(sub))  # Weight by cluster size
            corr_sum += w * c_mat  # Add weighted matrix
            weight_sum += w  # Add weight

    mean_corr = pd.DataFrame(corr_sum / max(weight_sum, 1.0), index=feats, columns=feats)  # Weighted mean correlation

    best_pair = ("", "")  # Strongest off-diagonal pair
    best_val = 0.0  # Signed correlation value
    best_abs = -1.0  # Largest absolute correlation
    for i in range(len(feats)):  # Upper triangle loop
        for j in range(i + 1, len(feats)):  # Distinct feature pair
            val = float(mean_corr.iloc[i, j])  # Correlation entry
            if abs(val) > best_abs:  # Check stronger magnitude
                best_abs = abs(val)  # Update max abs
                best_val = val  # Update signed value
                best_pair = (feats[i], feats[j])  # Update feature pair

    pair_str = f"{best_pair[0]} vs {best_pair[1]} (r={best_val:+.3f})"  # Summary text
    return mean_corr, pair_str, best_val  # Return matrix, string, and r


corr_m5, pair_m5, _ = fit_and_within_cluster_corr(df_valid, m5_features, k=3)  # Left: Model 5
corr_m3, pair_m3, _ = fit_and_within_cluster_corr(df_valid, m3_features, k=4)  # Middle: Model 3
corr_m1, pair_m1, _ = fit_and_within_cluster_corr(df_valid, m1_features, k=5)  # Right: Model 1

logger.info(  # Log strongest pairs to P3T2.log
    "[P3T2 | KMEANS | FEAT_HEATMAPS_CLEAN] M5(k=3): %s | M3(k=4): %s | M1(k=5): %s",  # Log template
    pair_m5, pair_m3, pair_m1,  # Log values
)  # End log

print(f"Strongest pair — Model 5 (k=3, left):   {pair_m5}")  # Print M5 strongest pair
print(f"Strongest pair — Model 3 (k=4, middle): {pair_m3}")  # Print M3 strongest pair
print(f"Strongest pair — Model 1 (k=5, right):  {pair_m1}")  # Print M1 strongest pair

# 2. Plot three side-by-side heatmaps without any colorbar (left to right: Model 5 -> Model 3 -> Model 1)
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))  # Three clean side-by-side panels

panels = [  # Left to right: k=3 -> k=4 -> k=5
    (corr_m5, f"Model 5: k=3 (no is_weekend)\nStrongest: {pair_m5}"),
    (corr_m3, f"Model 3: k=4 (no is_weekend)\nStrongest: {pair_m3}"),
    (corr_m1, f"Model 1: k=5 (with is_weekend)\nStrongest: {pair_m1}"),
]  # End panels

for ax, (c_df, title_str) in zip(axes, panels):  # Draw each heatmap cleanly
    mat = c_df.to_numpy(dtype=float)  # Correlation matrix
    ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")  # Heatmap grid (no colorbar)
    ax.set_xticks(range(len(c_df.columns)))  # X ticks
    ax.set_yticks(range(len(c_df.index)))  # Y ticks
    ax.set_xticklabels(c_df.columns, rotation=25, ha="right", fontsize=9)  # X labels
    ax.set_yticklabels(c_df.index, fontsize=9)  # Y labels
    ax.set_title(title_str, fontsize=10.5, pad=10)  # Panel title

    for r_idx in range(mat.shape[0]):  # Annotate each cell
        for c_idx in range(mat.shape[1]):  # Loop columns
            val = mat[r_idx, c_idx]  # Cell correlation
            txt_color = "white" if abs(val) > 0.55 else "black"  # Contrast-safe text color
            ax.text(c_idx, r_idx, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9)  # Value label

fig.suptitle("Feature-vs-Feature Correlation Heatmaps (Left to Right: Model 5 → Model 3 → Model 1)", fontsize=13, fontweight="bold", y=0.98)  # Title
fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.18, wspace=0.35)  # Clean spacing with no colorbar
plt.show()  # Render clean side-by-side heatmaps


# In[ ]:




