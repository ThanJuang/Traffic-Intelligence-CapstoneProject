#!/usr/bin/env python
# coding: utf-8

# In[4]:


# CODE BLOCK NAME: P3T2_ARM_Cell1_Setup_Logging_Load

# Line 03: Import standard OS, system, logging, path, and data libraries
import os
import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd

# Line 10: Import association rule mining libraries (mlxtend)
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Line 14: Define stage identifier and shared K-Means log destination ('../logs/P3T2.log')
STAGE_TAG = "P3T2 | ARM | CELL 1"
log_candidates = [
    Path("../logs/P3T2.log"),
    Path("logs/P3T2.log"),
    Path("P3T2.log"),
]
LOG_FILE = next((p for p in log_candidates if p.parent.exists()), Path("../logs/P3T2.log"))
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)  # Line 22: Ensure logs folder exists before opening file

# Line 24: Configure logger and clear existing handlers to avoid duplicate lines on re-run
logger = logging.getLogger("P3T2_Pipeline")
logger.setLevel(logging.INFO)
logger.handlers.clear()

# Line 29: Set log format matching K-Means timestamps and levels
formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Line 35: Add file handler so ARM entries append to P3T2.log
file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Line 40: Add console handler so logs print in notebook cell output
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

# Line 45: Log Cell 1 initialization to P3T2.log
logger.info(f"=== [{STAGE_TAG}] Libraries & Logging Initialized (log_file={LOG_FILE.resolve()}) ===")

# Line 48: Search common relative directories and parent project folders for 'Traffic_Volume_MLTraining_Ready'
target_stem = "Traffic_Volume_MLTraining_Ready"
search_roots = [
    Path("."),
    Path("Instructions&Data"),
    Path("../Instructions&Data"),
    Path("../../Instructions&Data"),
    Path(".."),
    Path("../.."),
]

# Line 60: Collect candidate paths (exact stem with extensions + recursive match)
candidates = []
for root in search_roots:
    if not root.exists():
        continue
    for ext in (".csv", ".xlsx", ".xls", ""):
        p = root / f"{target_stem}{ext}"
        if p.is_file():
            candidates.append(p.resolve())
    for match in root.rglob(f"*{target_stem}*"):
        if match.is_file() and match.suffix.lower() != ".ipynb":
            candidates.append(match.resolve())

# Line 74: Deduplicate found paths while preserving discovery order
unique_candidates = list(dict.fromkeys(candidates))
dataset_path = unique_candidates[0] if unique_candidates else None

# Line 78: If not found automatically in local Jupyter, prompt user for exact path
if dataset_path is None:
    logger.warning(f"[{STAGE_TAG}] '{target_stem}' not found in standard relative paths; cwd={Path.cwd().resolve()}")
    print("Files in current working directory:", [f.name for f in Path.cwd().iterdir() if f.is_file()])
    manual_input = input(
        "Enter the full or relative path to Traffic_Volume_MLTraining_Ready (.csv or .xlsx): "
    ).strip().strip('"').strip("'")
    if manual_input:
        manual_path = Path(manual_input).expanduser()
        if manual_path.is_file():
            dataset_path = manual_path.resolve()

# Line 91: Final check before reading
if dataset_path is None or not dataset_path.is_file():
    logger.error(f"[{STAGE_TAG}] Could not resolve valid path for '{target_stem}'.")
    raise FileNotFoundError(
        f"File not found. Current working directory is: {Path.cwd().resolve()}"
    )

# Line 98: Load Excel or CSV depending on file suffix
if dataset_path.suffix.lower() in {".xlsx", ".xls"}:
    df_p3t2 = pd.read_excel(dataset_path)
else:
    df_p3t2 = pd.read_csv(dataset_path)

# Line 104: Log loaded dataset path, shape, and column names into P3T2.log
logger.info(
    f"[{STAGE_TAG}] Loaded dataset from '{dataset_path}' | shape={df_p3t2.shape} | "
    f"columns={list(df_p3t2.columns)}"
)

# Line 110: Preview first 5 rows
df_p3t2.head()


# In[5]:


# CODE BLOCK NAME: P3T2_ARM_Cell2_Discretize_Boolean_Encode

# Line 03: Define stage tag and reuse existing logger (or initialize safely if running standalone)
STAGE_TAG = "P3T2 | ARM | CELL 2"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Log start of Cell 2 discretization and boolean encoding
logger.info(f"=== [{STAGE_TAG}] Starting Discretization & Boolean Encoding | input_shape={df_p3t2.shape} ===")
df_disc = df_p3t2.copy()  # Line 20: Work on a copy so raw df_p3t2 remains untouched

# Line 22: Helper to find the first matching column name from a list of candidates (case-insensitive fallback)
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    lower_map = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

# Line 33: 1. DISCRETIZE TIME OF DAY (from 'hour' or timestamp column if present)
hour_col = find_col(df_disc, ["hour", "Hour", "hr"])
dt_col = find_col(df_disc, ["date_time", "dt_iso", "timestamp", "datetime", "date"])
if hour_col is not None:
    hr_vals = pd.to_numeric(df_disc[hour_col], errors="coerce")
elif dt_col is not None:
    hr_vals = pd.to_datetime(df_disc[dt_col], errors="coerce").dt.hour
else:
    hr_vals = None

if hr_vals is not None:
    # Line 45: Bucket 24-hour clock into interpretable traffic periods
    df_disc["time_of_day_bin"] = pd.cut(
        hr_vals,
        bins=[-1, 5, 9, 15, 19, 23],
        labels=[
            "TimeOfDay=Overnight_00_05",
            "TimeOfDay=AM_Peak_06_09",
            "TimeOfDay=Midday_10_15",
            "TimeOfDay=PM_Peak_16_19",
            "TimeOfDay=Evening_20_23",
        ],
    ).astype(str)
    logger.info(f"[{STAGE_TAG}] Discretized time of day using '{hour_col or dt_col}' -> {df_disc['time_of_day_bin'].value_counts().to_dict()}")
else:
    logger.warning(f"[{STAGE_TAG}] No hour or datetime column found; skipped time_of_day_bin.")

# Line 61: 2. DISCRETIZE WEEKDAY TYPE (from 'is_weekend', 'day_of_week', or datetime)
wknd_col = find_col(df_disc, ["is_weekend", "weekend"])
dow_col = find_col(df_disc, ["day_of_week", "dayofweek", "weekday"])
if wknd_col is not None:
    # Line 65: Map boolean/0-1/text weekend indicator to Weekday vs Weekend
    wknd_num = pd.to_numeric(df_disc[wknd_col], errors="coerce")
    if wknd_num.notna().all():
        df_disc["weekday_type_bin"] = np.where(wknd_num >= 1, "DayType=Weekend", "DayType=Weekday")
    else:
        df_disc["weekday_type_bin"] = np.where(
            df_disc[wknd_col].astype(str).str.lower().isin(["true", "1", "yes", "weekend"]),
            "DayType=Weekend",
            "DayType=Weekday",
        )
    logger.info(f"[{STAGE_TAG}] Discretized weekday type from '{wknd_col}' -> {pd.Series(df_disc['weekday_type_bin']).value_counts().to_dict()}")
elif dt_col is not None:
    dow = pd.to_datetime(df_disc[dt_col], errors="coerce").dt.dayofweek
    df_disc["weekday_type_bin"] = np.where(dow >= 5, "DayType=Weekend", "DayType=Weekday")
    logger.info(f"[{STAGE_TAG}] Derived weekday type from '{dt_col}' -> {pd.Series(df_disc['weekday_type_bin']).value_counts().to_dict()}")
else:
    logger.warning(f"[{STAGE_TAG}] No weekend/day-of-week/datetime column found; skipped weekday_type_bin.")

# Line 84: 3. DISCRETIZE WEATHER (prefer 'weather_severity', fallback to 'weather_main' / 'weather')
w_sev_col = find_col(df_disc, ["weather_severity", "weather_score"])
w_cat_col = find_col(df_disc, ["weather_main", "weather", "weather_description"])
if w_sev_col is not None:
    w_vals = pd.to_numeric(df_disc[w_sev_col], errors="coerce")
    # Line 90: Bucket weather severity into Low/Clear, Moderate, and Severe tiers
    df_disc["weather_bin"] = pd.cut(
        w_vals,
        bins=[-np.inf, 0.5, 1.5, np.inf],
        labels=[
            "Weather=Low_Clear",
            "Weather=Moderate",
            "Weather=Severe_High",
        ],
    ).astype(str)
    logger.info(f"[{STAGE_TAG}] Discretized weather from '{w_sev_col}' -> {pd.Series(df_disc['weather_bin']).value_counts().to_dict()}")
elif w_cat_col is not None:
    df_disc["weather_bin"] = "Weather=" + df_disc[w_cat_col].astype(str).str.strip()
    logger.info(f"[{STAGE_TAG}] Encoded weather labels from '{w_cat_col}' -> {pd.Series(df_disc['weather_bin']).value_counts().to_dict()}")
else:
    logger.warning(f"[{STAGE_TAG}] No weather column found; skipped weather_bin.")

# Line 108: 4. DISCRETIZE CONGESTION LEVEL (prefer 'congestion_4tier', fallback to quantile bins of 'traffic_volume')
cong_col = find_col(df_disc, ["congestion_4tier", "congestion_level", "congestion"])
vol_col = find_col(df_disc, ["traffic_volume", "volume"])
if cong_col is not None and df_disc[cong_col].notna().sum() > 0:
    df_disc["congestion_bin"] = "Congestion=" + df_disc[cong_col].astype(str).str.strip()
    logger.info(f"[{STAGE_TAG}] Used existing congestion column '{cong_col}' -> {pd.Series(df_disc['congestion_bin']).value_counts().to_dict()}")
elif vol_col is not None:
    vol_vals = pd.to_numeric(df_disc[vol_col], errors="coerce")
    # Line 117: Use 4 quantile tiers (Low, Moderate, High, Severe) when explicit congestion tier is absent
    df_disc["congestion_bin"] = pd.qcut(
        vol_vals,
        q=4,
        labels=[
            "Congestion=Q1_Low",
            "Congestion=Q2_Moderate",
            "Congestion=Q3_High",
            "Congestion=Q4_Severe",
        ],
        duplicates="drop",
    ).astype(str)
    logger.info(f"[{STAGE_TAG}] Discretized '{vol_col}' into quartile congestion tiers -> {pd.Series(df_disc['congestion_bin']).value_counts().to_dict()}")
else:
    logger.warning(f"[{STAGE_TAG}] No congestion or traffic_volume column found; skipped congestion_bin.")

# Line 133: Collect all created discrete feature columns
discrete_cols = [c for c in ["time_of_day_bin", "weekday_type_bin", "weather_bin", "congestion_bin"] if c in df_disc.columns]
if not discrete_cols:
    logger.error(f"[{STAGE_TAG}] No discrete columns were created; check available columns: {list(df_disc.columns)}")
    raise ValueError("No discrete columns could be created from df_p3t2.")

# Line 139: Replace string 'nan' from pd.cut/astype(str) with proper np.nan, then drop rows missing discrete items
for col in discrete_cols:
    df_disc[col] = df_disc[col].replace({"nan": np.nan, "None": np.nan})

rows_before = len(df_disc)
df_disc_clean = df_disc.dropna(subset=discrete_cols).copy()
rows_after = len(df_disc_clean)
logger.info(f"[{STAGE_TAG}] Filtered missing discrete values: {rows_before} -> {rows_after} rows (dropped {rows_before - rows_after})")

# Line 149: Convert discrete columns into a strictly BOOLEAN (True/False) one-hot DataFrame for mlxtend
df_arm_bool = pd.get_dummies(df_disc_clean[discrete_cols], prefix="", prefix_sep="", dtype=bool)
df_arm_bool = df_arm_bool.loc[:, ~df_arm_bool.columns.duplicated()]  # Line 151: Guard against duplicate item names

# Line 153: Log boolean matrix dimensions, dtype confirmation, and top item frequencies
logger.info(
    f"[{STAGE_TAG}] Boolean ARM matrix ready: df_arm_bool.shape={df_arm_bool.shape} | "
    f"all_bool={bool((df_arm_bool.dtypes == bool).all())}"
)
logger.info(f"[{STAGE_TAG}] Item support summary: {df_arm_bool.mean().round(4).to_dict()}")

# Line 160: Preview boolean matrix and item support rates
print("Boolean matrix shape:", df_arm_bool.shape)
df_arm_bool.head()


# In[6]:


# CODE BLOCK NAME: P3T2_ARM_Cell3_Model1_Apriori_Rules

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 3 | MODEL 1"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 1 hyperparameters
MODEL_NAME = "Model_1_Apriori_AllWeather"
MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.50
MIN_LIFT = 1.2
MAX_LEN = 4
WEATHER_SCOPE = "All_11_Weather_Items"

# Line 26: Log Model 1 configuration before mining
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool.shape} ==="
)

# Line 34: Verify boolean matrix exists and contains only boolean columns
if "df_arm_bool" not in globals() or not isinstance(df_arm_bool, pd.DataFrame):
    raise NameError("df_arm_bool not found. Run Cell 2 first.")
if not (df_arm_bool.dtypes == bool).all():
    df_arm_bool = df_arm_bool.astype(bool)

# Line 40: Mine frequent itemsets using Apriori
frequent_itemsets_m1 = apriori(
    df_arm_bool,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN,
)
logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m1)}")

# Line 50: Generate association rules using confidence threshold, then filter by lift and congestion consequent
if len(frequent_itemsets_m1) > 0:
    raw_rules_m1 = association_rules(
        frequent_itemsets_m1,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    # Line 58: Keep only rules whose consequent set includes at least one 'Congestion=' item
    congestion_mask = raw_rules_m1["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m1 = raw_rules_m1[congestion_mask & (raw_rules_m1["lift"] >= MIN_LIFT)].copy()

    # Line 65: Sort rules by lift (descending), then confidence, then support for clear inspection
    rules_m1 = rules_m1.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m1 = pd.DataFrame()
    rules_m1 = pd.DataFrame()

# Line 76: Log summary counts of raw and filtered congestion rules for Model 1
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m1)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m1)}"
)

# Line 83: Format frozensets as readable strings for display and inspection
if not rules_m1.empty:
    rules_m1_display = rules_m1.copy()
    rules_m1_display["antecedents_str"] = rules_m1_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m1_display["consequents_str"] = rules_m1_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m1)} rules")
    display(rules_m1_display[cols_to_show].head(15))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[7]:


# CODE BLOCK NAME: P3T2_ARM_Cell4_Model2_Apriori_Sup002

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 4 | MODEL 2"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 2 hyperparameters (Issue 2 = B -> min_support = 0.02)
MODEL_NAME = "Model_2_Apriori_Sup002"
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.50
MIN_LIFT = 1.2
MAX_LEN = 4
WEATHER_SCOPE = "All_11_Weather_Items"

# Line 26: Log Model 2 configuration before mining
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool.shape} ==="
)

# Line 34: Verify boolean matrix exists and contains only boolean columns
if "df_arm_bool" not in globals() or not isinstance(df_arm_bool, pd.DataFrame):
    raise NameError("df_arm_bool not found. Run Cell 2 first.")
if not (df_arm_bool.dtypes == bool).all():
    df_arm_bool = df_arm_bool.astype(bool)

# Line 40: Mine frequent itemsets using Apriori with min_support = 0.02
frequent_itemsets_m2 = apriori(
    df_arm_bool,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN,
)
logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m2)}")

# Line 50: Generate association rules using confidence threshold, then filter by lift and congestion consequent
if len(frequent_itemsets_m2) > 0:
    raw_rules_m2 = association_rules(
        frequent_itemsets_m2,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    # Line 58: Keep only rules whose consequent set includes at least one 'Congestion=' item
    congestion_mask_m2 = raw_rules_m2["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m2 = raw_rules_m2[congestion_mask_m2 & (raw_rules_m2["lift"] >= MIN_LIFT)].copy()

    # Line 65: Sort rules by lift (descending), then confidence, then support for clear inspection
    rules_m2 = rules_m2.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m2 = pd.DataFrame()
    rules_m2 = pd.DataFrame()

# Line 76: Log summary counts of raw and filtered congestion rules for Model 2
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m2)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m2)}"
)

# Line 83: Format frozensets as readable strings for display and inspection
if not rules_m2.empty:
    rules_m2_display = rules_m2.copy()
    rules_m2_display["antecedents_str"] = rules_m2_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m2_display["consequents_str"] = rules_m2_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m2)} rules")
    display(rules_m2_display[cols_to_show].head(20))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[8]:


# CODE BLOCK NAME: P3T2_ARM_Cell5_Model3_Apriori_Sup002_Conf070

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 5 | MODEL 3"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 3 hyperparameters (Model 2 + min_confidence = 0.70)
MODEL_NAME = "Model_3_Apriori_Sup002_Conf070"
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.70
MIN_LIFT = 1.2
MAX_LEN = 4
WEATHER_SCOPE = "All_11_Weather_Items"

# Line 26: Log Model 3 configuration before mining
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool.shape} ==="
)

# Line 34: Verify boolean matrix exists and contains only boolean columns
if "df_arm_bool" not in globals() or not isinstance(df_arm_bool, pd.DataFrame):
    raise NameError("df_arm_bool not found. Run Cell 2 first.")
if not (df_arm_bool.dtypes == bool).all():
    df_arm_bool = df_arm_bool.astype(bool)

# Line 40: Reuse frequent_itemsets_m2 if already mined at identical min_support & max_len, else mine fresh
if "frequent_itemsets_m2" in globals() and isinstance(frequent_itemsets_m2, pd.DataFrame) and len(frequent_itemsets_m2) > 0:
    frequent_itemsets_m3 = frequent_itemsets_m2.copy()
    logger.info(f"[{STAGE_TAG}] Reusing Model 2 frequent itemsets (min_support={MIN_SUPPORT}): count={len(frequent_itemsets_m3)}")
else:
    frequent_itemsets_m3 = apriori(
        df_arm_bool,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=MAX_LEN,
    )
    logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m3)}")

# Line 54: Generate association rules with min_confidence = 0.70, then filter by lift and congestion consequent
if len(frequent_itemsets_m3) > 0:
    raw_rules_m3 = association_rules(
        frequent_itemsets_m3,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    # Line 62: Keep only rules whose consequent set includes at least one 'Congestion=' item
    congestion_mask_m3 = raw_rules_m3["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m3 = raw_rules_m3[congestion_mask_m3 & (raw_rules_m3["lift"] >= MIN_LIFT)].copy()

    # Line 69: Sort rules by lift (descending), then confidence, then support for clear inspection
    rules_m3 = rules_m3.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m3 = pd.DataFrame()
    rules_m3 = pd.DataFrame()

# Line 80: Log summary counts of raw and filtered congestion rules for Model 3
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m3)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m3)}"
)

# Line 87: Format frozensets as readable strings for display and inspection
if not rules_m3.empty:
    rules_m3_display = rules_m3.copy()
    rules_m3_display["antecedents_str"] = rules_m3_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m3_display["consequents_str"] = rules_m3_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m3)} rules")
    display(rules_m3_display[cols_to_show].head(25))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[9]:


# CODE BLOCK NAME: P3T2_ARM_Cell7_Model4_Apriori_Sup002_Hourly0_23

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 7 | MODEL 4"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 4 hyperparameters (Model 2 + ungrouped Hour 0-23)
MODEL_NAME = "Model_4_Apriori_Sup002_Hourly0_23"
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.50
MIN_LIFT = 1.2
MAX_LEN = 4
TIME_SCOPE = "Ungrouped_Hour_0_23"
WEATHER_SCOPE = "All_11_Weather_Items"


# Line 28: Build boolean matrix with ungrouped 0-23 hour items (replaces grouped TimeOfDay=* bins)
def build_hourly_arm_matrix() -> pd.DataFrame:
    # Case 1: df_arm_bool already contains Hour_0..Hour_23 or TimeOfDay=Hour_0..23 style columns
    if "df_arm_bool" in globals() and isinstance(df_arm_bool, pd.DataFrame):
        hourly_cols = [
            c for c in df_arm_bool.columns
            if any(tok in str(c) for tok in ["Hour_", "hour_", "TimeOfDay=H", "Hour="])
        ]
        if len(hourly_cols) >= 20:
            non_grouped_time = [
                c for c in df_arm_bool.columns
                if not (str(c).startswith("TimeOfDay=") and c not in hourly_cols)
            ]
            out = df_arm_bool[non_grouped_time].copy().astype(bool)
            return out

    # Case 2: Extract hour (0-23) from an existing source DataFrame + keep DayType, Weather, Congestion from df_arm_bool
    if "df_arm_bool" not in globals() or not isinstance(df_arm_bool, pd.DataFrame):
        raise NameError("df_arm_bool not found. Run earlier preprocessing/ARM cells first.")

    keep_cols = [
        c for c in df_arm_bool.columns
        if not str(c).startswith("TimeOfDay=")
    ]
    base_bool = df_arm_bool[keep_cols].copy().astype(bool)

    hour_series = None
    for src_name in ["df_ml", "df_train", "df_traffic", "df_clean", "df_arm"]:
        if src_name in globals() and isinstance(globals()[src_name], pd.DataFrame):
            src_df = globals()[src_name]
            for col_cand in ["hour", "Hour", "hr", "time_hour"]:
                if col_cand in src_df.columns and len(src_df) == len(base_bool):
                    hour_series = pd.to_numeric(src_df[col_cand], errors="coerce")
                    break
            if hour_series is None:
                for dt_cand in ["date_time", "datetime", "timestamp", "ds"]:
                    if dt_cand in src_df.columns and len(src_df) == len(base_bool):
                        dt_parsed = pd.to_datetime(src_df[dt_cand], errors="coerce")
                        if dt_parsed.notna().any():
                            hour_series = dt_parsed.dt.hour
                            break
            if hour_series is not None:
                break

    if hour_series is None or hour_series.isna().all():
        raise ValueError(
            "Could not find 0-23 hourly columns or a raw hour/datetime column of matching length "
            f"({len(base_bool)} rows). Please share the column names of your source DataFrame."
        )

    hour_dummies = pd.DataFrame(
        {f"Hour={int(h)}": (hour_series == h).fillna(False).to_numpy(dtype=bool) for h in range(24)},
        index=base_bool.index,
    )
    return pd.concat([base_bool, hour_dummies], axis=1)


df_arm_bool_hourly = build_hourly_arm_matrix()

# Line 94: Log Model 4 configuration before mining
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"time_scope={TIME_SCOPE} | weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool_hourly.shape} ==="
)

# Line 102: Mine frequent itemsets using Apriori
frequent_itemsets_m4 = apriori(
    df_arm_bool_hourly,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN,
)
logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m4)}")

# Line 112: Generate association rules using confidence threshold, then filter by lift and congestion consequent
if len(frequent_itemsets_m4) > 0:
    raw_rules_m4 = association_rules(
        frequent_itemsets_m4,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    congestion_mask_m4 = raw_rules_m4["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m4 = raw_rules_m4[congestion_mask_m4 & (raw_rules_m4["lift"] >= MIN_LIFT)].copy()
    rules_m4 = rules_m4.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m4 = pd.DataFrame()
    rules_m4 = pd.DataFrame()

# Line 132: Log summary counts of raw and filtered congestion rules for Model 4
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m4)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m4)}"
)

# Line 139: Format frozensets as readable strings for display and inspection
if not rules_m4.empty:
    rules_m4_display = rules_m4.copy()
    rules_m4_display["antecedents_str"] = rules_m4_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m4_display["consequents_str"] = rules_m4_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m4)} rules")
    display(rules_m4_display[cols_to_show].head(25))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[10]:


for name, obj in globals().items():
    if isinstance(obj, pd.DataFrame) and len(obj) == 48187:
        print(f"{name}: shape={obj.shape} | cols={list(obj.columns)}")


# In[11]:


snapshot = list(globals().items())
for name, obj in snapshot:
    if isinstance(obj, pd.DataFrame):
        print(f"{name}: shape={obj.shape} | cols={list(obj.columns)}")


# In[12]:


# CODE BLOCK NAME: P3T2_ARM_Cell7_Model4_Apriori_Sup002_Hourly0_23

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 7 | MODEL 4"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 4 hyperparameters (Model 2 + ungrouped Hour 0-23)
MODEL_NAME = "Model_4_Apriori_Sup002_Hourly0_23"
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.50
MIN_LIFT = 1.2
MAX_LEN = 4
TIME_SCOPE = "Ungrouped_Hour_0_23"
WEATHER_SCOPE = "All_11_Weather_Items"


# Line 28: Build boolean matrix with ungrouped 0-23 hour items (replaces grouped TimeOfDay=* bins)
def build_hourly_arm_matrix() -> pd.DataFrame:
    if "df_arm_bool" not in globals() or not isinstance(df_arm_bool, pd.DataFrame):
        raise NameError("df_arm_bool not found. Run earlier preprocessing/ARM cells first.")

    keep_cols = [
        c for c in df_arm_bool.columns
        if not str(c).startswith("TimeOfDay=")
    ]
    base_bool = df_arm_bool[keep_cols].copy().astype(bool)

    hour_series = None
    for src_name in ["df_disc_clean", "df_disc"]:
        if src_name in globals() and isinstance(globals()[src_name], pd.DataFrame):
            src_df = globals()[src_name]
            if "hour" in src_df.columns and len(src_df) == len(base_bool):
                hour_series = pd.to_numeric(src_df["hour"], errors="coerce")
                break

    if hour_series is None or hour_series.isna().all():
        raise ValueError("Could not find 'hour' column of matching length in df_disc_clean or df_disc.")

    hour_dummies = pd.DataFrame(
        {f"Hour={int(h)}": (hour_series == h).fillna(False).to_numpy(dtype=bool) for h in range(24)},
        index=base_bool.index,
    )
    return pd.concat([base_bool, hour_dummies], axis=1)


df_arm_bool_hourly = build_hourly_arm_matrix()

# Line 66: Log Model 4 configuration before mining
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"time_scope={TIME_SCOPE} | weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool_hourly.shape} ==="
)

# Line 74: Mine frequent itemsets using Apriori
frequent_itemsets_m4 = apriori(
    df_arm_bool_hourly,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN,
)
logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m4)}")

# Line 84: Generate association rules using confidence threshold, then filter by lift and congestion consequent
if len(frequent_itemsets_m4) > 0:
    raw_rules_m4 = association_rules(
        frequent_itemsets_m4,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    congestion_mask_m4 = raw_rules_m4["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m4 = raw_rules_m4[congestion_mask_m4 & (raw_rules_m4["lift"] >= MIN_LIFT)].copy()
    rules_m4 = rules_m4.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m4 = pd.DataFrame()
    rules_m4 = pd.DataFrame()

# Line 104: Log summary counts of raw and filtered congestion rules for Model 4
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m4)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m4)}"
)

# Line 111: Format frozensets as readable strings for display and inspection
if not rules_m4.empty:
    rules_m4_display = rules_m4.copy()
    rules_m4_display["antecedents_str"] = rules_m4_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m4_display["consequents_str"] = rules_m4_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m4)} rules")
    display(rules_m4_display[cols_to_show].head(25))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[13]:


# CODE BLOCK NAME: P3T2_ARM_Cell8_Model5_Apriori_Sup002_Conf070_Hourly0_23

# Line 03: Define stage/model tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 8 | MODEL 5"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Lock in Model 5 hyperparameters (Model 3 + ungrouped Hour 0-23, min_confidence = 0.70)
MODEL_NAME = "Model_5_Apriori_Sup002_Conf070_Hourly0_23"
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.70
MIN_LIFT = 1.2
MAX_LEN = 4
TIME_SCOPE = "Ungrouped_Hour_0_23"
WEATHER_SCOPE = "All_11_Weather_Items"

# Line 27: Verify hourly boolean matrix exists
if "df_arm_bool_hourly" not in globals() or not isinstance(df_arm_bool_hourly, pd.DataFrame):
    raise NameError("df_arm_bool_hourly not found. Run Model 4 cell first.")

# Line 31: Log Model 5 configuration before rule generation
logger.info(
    f"=== [{STAGE_TAG}] Starting {MODEL_NAME} | algo=apriori | min_support={MIN_SUPPORT} | "
    f"min_confidence={MIN_CONFIDENCE} | min_lift={MIN_LIFT} | max_len={MAX_LEN} | "
    f"time_scope={TIME_SCOPE} | weather_scope={WEATHER_SCOPE} | input_shape={df_arm_bool_hourly.shape} ==="
)

# Line 39: Reuse frequent_itemsets_m4 if already mined at identical min_support & max_len, else mine fresh
if "frequent_itemsets_m4" in globals() and isinstance(frequent_itemsets_m4, pd.DataFrame) and len(frequent_itemsets_m4) > 0:
    frequent_itemsets_m5 = frequent_itemsets_m4.copy()
    logger.info(f"[{STAGE_TAG}] Reusing Model 4 frequent itemsets (min_support={MIN_SUPPORT}): count={len(frequent_itemsets_m5)}")
else:
    frequent_itemsets_m5 = apriori(
        df_arm_bool_hourly,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=MAX_LEN,
    )
    logger.info(f"[{STAGE_TAG}] Frequent itemsets mined: count={len(frequent_itemsets_m5)}")

# Line 53: Generate association rules with min_confidence = 0.70, then filter by lift and congestion consequent
if len(frequent_itemsets_m5) > 0:
    raw_rules_m5 = association_rules(
        frequent_itemsets_m5,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    congestion_mask_m5 = raw_rules_m5["consequents"].apply(
        lambda items: any(str(item).startswith("Congestion=") for item in items)
    )
    rules_m5 = raw_rules_m5[congestion_mask_m5 & (raw_rules_m5["lift"] >= MIN_LIFT)].copy()
    rules_m5 = rules_m5.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
else:
    raw_rules_m5 = pd.DataFrame()
    rules_m5 = pd.DataFrame()

# Line 73: Log summary counts of raw and filtered congestion rules for Model 5
logger.info(
    f"[{STAGE_TAG}] {MODEL_NAME} complete | raw_rules={len(raw_rules_m5)} | "
    f"filtered_congestion_rules(lift>={MIN_LIFT})={len(rules_m5)}"
)

# Line 80: Format frozensets as readable strings for display and inspection
if not rules_m5.empty:
    rules_m5_display = rules_m5.copy()
    rules_m5_display["antecedents_str"] = rules_m5_display["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    rules_m5_display["consequents_str"] = rules_m5_display["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print(f"Filtered Congestion Rules for {MODEL_NAME}: {len(rules_m5)} rules")
    display(rules_m5_display[cols_to_show].head(25))
else:
    print(f"No rules met min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, lift>={MIN_LIFT}, and Congestion= consequent.")


# In[14]:


# CODE BLOCK NAME: P3T2_ARM_Cell9A_Prediction_Machine_Definition_M5_Fallback_M4

# Line 03: Define stage tag and retrieve shared logger from P3T2_Pipeline
STAGE_TAG = "P3T2 | ARM | CELL 9A | PREDICTOR_DEF"
logger = logging.getLogger("P3T2_Pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _log_path = next((p for p in [Path("../logs/P3T2.log"), Path("logs/P3T2.log"), Path("P3T2.log")] if p.parent.exists()), Path("../logs/P3T2.log"))
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)

# Line 18: Define numbered menus mapped to df_arm_bool_hourly column names
DAY_TYPE_MENU = {
    0: (None, "Any / Skip Day Type"),
    1: ("DayType=Weekday", "Weekday"),
    2: ("DayType=Weekend", "Weekend"),
}

# Line 25: Map menu choices 1..24 directly to Hour=0..Hour=23 (0 = skip)
HOUR_MENU = {0: (None, "Any / Skip Hour")} | {
    h + 1: (f"Hour={h}", f"Hour {h} ({h:02d}:00 - {h:02d}:59)")
    for h in range(24)
}

WEATHER_MENU = {
    0: (None, "Any / Skip Weather"),
    1: ("Weather=Clear", "Clear"),
    2: ("Weather=Clouds", "Clouds"),
    3: ("Weather=Mist", "Mist"),
    4: ("Weather=Rain", "Rain"),
    5: ("Weather=Snow", "Snow"),
    6: ("Weather=Drizzle", "Drizzle"),
    7: ("Weather=Haze", "Haze"),
    8: ("Weather=Thunderstorm", "Thunderstorm"),
    9: ("Weather=Fog", "Fog"),
    10: ("Weather=Smoke", "Smoke"),
    11: ("Weather=Squall", "Squall"),
}


# Line 54: Input validation helper with strict integer & range error prevention
def prompt_menu_choice(title: str, menu: dict) -> int:
    valid_keys = sorted(menu.keys())
    while True:
        print(f"\n--- {title} ---")
        for k in valid_keys:
            _, label = menu[k]
            print(f"  [{k}] {label}")
        raw = input(f"Enter number [{valid_keys[0]}..{valid_keys[-1]}]: ").strip()

        if raw == "":
            print("Input error: empty entry is not allowed. Please enter a valid number.")
            continue
        try:
            choice = int(raw)
        except ValueError:
            print(f"Input error: '{raw}' is not a valid whole number. Please try again.")
            continue

        if choice not in menu:
            print(f"Input error: {choice} is out of range. Choose from {valid_keys[0]}..{valid_keys[-1]}.")
            continue

        return choice


# Line 82: Extract congestion consequent label(s) cleanly from a rule consequent frozenset
def extract_congestion_targets(consequents_set) -> list:
    targets = [str(item).split("=", 1)[1] for item in consequents_set if str(item).startswith("Congestion=")]
    return sorted(targets)


# Line 88: Query a single rule DataFrame for matching rules and return best match
def find_best_rule_match(rules_df: pd.DataFrame, selected_items: set) -> dict | None:
    if rules_df is None or not isinstance(rules_df, pd.DataFrame) or rules_df.empty:
        return None

    matched_rows = []
    for _, row in rules_df.iterrows():
        ant_set = set(row["antecedents"])
        if len(ant_set) > 0 and ant_set.issubset(selected_items):
            targets = extract_congestion_targets(row["consequents"])
            if targets:
                matched_rows.append({
                    "specificity": len(ant_set),
                    "lift": float(row["lift"]),
                    "confidence": float(row["confidence"]),
                    "support": float(row["support"]),
                    "antecedents_str": ", ".join(sorted(map(str, ant_set))),
                    "congestion": ", ".join(targets),
                    "consequents_str": ", ".join(sorted(map(str, row["consequents"]))),
                })

    if not matched_rows:
        return None

    # Line 117: Rank matches by specificity (most conditions first), then lift, confidence, support
    matched_rows.sort(
        key=lambda r: (r["specificity"], r["lift"], r["confidence"], r["support"]),
        reverse=True,
    )
    return {
        "congestion": matched_rows[0]["congestion"],
        "match_count": len(matched_rows),
        "top_rule": matched_rows[0],
    }


# Line 131: Predict congestion using Model 5 first, falling back to Model 4 if needed
def predict_congestion_m5_fallback_m4(selected_items: set) -> dict:
    m5_match = find_best_rule_match(rules_m5, selected_items)
    if m5_match is not None:
        return {
            "source_model": "Model 5 (Primary | sup=0.02, conf=0.70, 0-23h)",
            "used_fallback": False,
            **m5_match,
        }

    m4_match = find_best_rule_match(rules_m4, selected_items)
    if m4_match is not None:
        return {
            "source_model": "Model 4 (Fallback | sup=0.02, conf=0.50, 0-23h)",
            "used_fallback": True,
            **m4_match,
        }

    return {
        "source_model": "None (Model 5 & Model 4)",
        "used_fallback": False,
        "congestion": "No matching rule found",
        "match_count": 0,
        "top_rule": None,
    }


# Line 162: Run interactive single-prediction traffic machine
def run_prediction_machine():
    missing = [name for name in ["rules_m5", "rules_m4"] if name not in globals()]
    if missing:
        raise NameError(f"Missing required rule tables: {missing}. Run Model 4 and Model 5 cells first.")

    while True:
        day_choice = prompt_menu_choice("Select Day Type", DAY_TYPE_MENU)
        hour_choice = prompt_menu_choice("Select Hour of Day (0-23)", HOUR_MENU)
        weather_choice = prompt_menu_choice("Select Weather Condition", WEATHER_MENU)

        selected_items = set()
        summary_parts = []
        for choice, menu in [(day_choice, DAY_TYPE_MENU), (hour_choice, HOUR_MENU), (weather_choice, WEATHER_MENU)]:
            item_name, label = menu[choice]
            if item_name is not None:
                selected_items.add(item_name)
                summary_parts.append(f"{label} [{choice}]")
            else:
                summary_parts.append("Any [0]")

        if not selected_items:
            print("\nError prevention: All three inputs were set to 0 (Any). Please select at least one condition.")
            continue

        result = predict_congestion_m5_fallback_m4(selected_items)

        print("\n" + "=" * 68)
        print("INPUT SUMMARY:", " | ".join(summary_parts))
        print("ACTIVE ITEMS :", sorted(selected_items))
        print("-" * 68)
        print(f"PREDICTED CONGESTION : {result['congestion']}")
        print(f"ACTIVE MODEL         : {result['source_model']}")

        if result["top_rule"] is not None:
            top = result["top_rule"]
            print(f"MATCHING RULES       : {result['match_count']}")
            print(f"TOP RULE             : ({top['antecedents_str']}) => ({top['consequents_str']})")
            print(f"METRICS              : conf={top['confidence']:.4f} | lift={top['lift']:.4f} | sup={top['support']:.4f}")
        else:
            print("MATCHING RULES       : 0")
        print("=" * 68)

        logger.info(
            f"[{STAGE_TAG}] items={sorted(selected_items)} | "
            f"congestion={result['congestion']} | source={result['source_model']} | "
            f"fallback={result['used_fallback']} | matches={result['match_count']}"
        )

        while True:
            again = input("\nRun another prediction? [1 = Yes, 2 = Exit]: ").strip()
            if again in ("1", "2"):
                break
            print("Input error: please enter 1 for Yes or 2 to Exit.")

        if again == "2":
            print("Traffic Prediction Machine closed.")
            break


# In[15]:


run_prediction_machine()


# In[16]:


run_prediction_machine()


# In[ ]:




