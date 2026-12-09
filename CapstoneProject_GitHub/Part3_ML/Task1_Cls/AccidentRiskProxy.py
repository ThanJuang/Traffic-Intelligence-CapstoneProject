#!/usr/bin/env python
# coding: utf-8

# In[1]:


# proxy2
from pathlib import Path
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("accident_risk_proxy")

logger.info("Current working directory: %s", Path.cwd().resolve())

# 1. Search likely locations including Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data
search_dirs = [
    Path.home() / "Desktop" / "ML-AI" / "Module33_CapstoneProject" / "Instructions&Data",
    Path("../../Instructions&Data"),
    Path("../Instructions&Data"),
    Path("Instructions&Data"),
    Path.cwd(),
]

candidate_files = []
for d in search_dirs:
    if d.exists() and d.is_dir():
        for ext in ("*.csv", "*.xls", "*.xlsx"):
            candidate_files.extend(sorted(d.glob(f"Traffic_Volume_MLTraining_Ready*{ext[1:]}")))

# Fallback search under user home directory if still not found
if not candidate_files:
    for pattern in ("Traffic_Volume_MLTraining_Ready*.csv", "Traffic_Volume_MLTraining_Ready*.xls*"):
        candidate_files.extend(sorted(Path.home().rglob(pattern)))

input_path = candidate_files[0] if candidate_files else None
if input_path is None:
    logger.error("Could not locate Traffic_Volume_MLTraining_Ready file.")
    raise FileNotFoundError("Traffic_Volume_MLTraining_Ready file not found.")

logger.info("Loading dataset from: %s", input_path.resolve())
if input_path.suffix.lower() == ".csv":
    df = pd.read_csv(input_path)
else:
    try:
        df = pd.read_excel(input_path)
    except Exception:
        df = pd.read_csv(input_path)

logger.info("Loaded %d rows and %d columns.", len(df), df.shape[1])

# 2. Congestion category from data-driven quartiles of traffic_volume
q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
logger.info("traffic_volume quartiles -> Q1: %.2f, Median (Q2): %.2f, Q3: %.2f", q1, q2, q3)

def bucket_congestion(v: float) -> str:
    if v <= q1:
        return "Low"
    if v <= q2:
        return "Medium"
    if v <= q3:
        return "High"
    return "Severe"

df["congestion_category"] = df["traffic_volume"].apply(bucket_congestion)

# 3. Q1Q2 proxy accident-risk label (High/Severe congestion AND Q1/Q2 weather)
Q1_SEVERE_WEATHER = ["Rain", "Snow", "Thunderstorm", "Squall"]
Q2_LOW_VISIBILITY = ["Fog", "Mist", "Smoke"]

high_congestion = df["congestion_category"].isin(["High", "Severe"])
q1_mask = df["weather_main"].isin(Q1_SEVERE_WEATHER)
q2_mask = df["weather_main"].isin(Q2_LOW_VISIBILITY)
risky_weather = q1_mask | q2_mask

df["high_risk"] = (high_congestion & risky_weather).astype(int)

# 4. Log Q1Q2 summary counts & shares
total_rows = len(df)
n_high_cong = int(high_congestion.sum())
n_q1 = int(q1_mask.sum())
n_q2 = int(q2_mask.sum())
n_risky_w = int(risky_weather.sum())
n_pos = int(df["high_risk"].sum())
n_neg = int((df["high_risk"] == 0).sum())

logger.info("High/Severe congestion: %d (%.2f%%)", n_high_cong, 100 * n_high_cong / total_rows)
logger.info("Q1 (Rain/Snow/Storm no Drizzle): %d (%.2f%%)", n_q1, 100 * n_q1 / total_rows)
logger.info("Q2 (Fog/Mist/Smoke): %d (%.2f%%)", n_q2, 100 * n_q2 / total_rows)
logger.info("Risky weather (Q1 OR Q2): %d (%.2f%%)", n_risky_w, 100 * n_risky_w / total_rows)
logger.info(
    "Proxy target high_risk -> 1: %d (%.2f%%) | 0: %d (%.2f%%)",
    n_pos, 100 * n_pos / total_rows, n_neg, 100 * n_neg / total_rows,
)

if n_pos == 0:
    logger.warning("high_risk has zero positive records; check weather_main and traffic_volume values.")

# 5. Save versioned proxy dataset alongside source data for downstream notebooks
output_path = input_path.parent / "Traffic_Volume_HighRisk_Q1Q2.csv"
df.to_csv(output_path, index=False)
logger.info("Saved proxy dataset to: %s", output_path.resolve())


# In[2]:


# proxy3
from datetime import datetime
from pathlib import Path
import json
import logging

logger = logging.getLogger("accident_risk_proxy")

# Save persistent log file under top-level logs folder if present, else local logs/
candidate_log_dirs = [
    Path("../../logs"),
    Path("../logs"),
    Path("logs"),
]
log_dir = next((d for d in candidate_log_dirs if d.exists() and d.is_dir()), Path("logs"))
log_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = log_dir / f"accident_risk_proxy_{timestamp}.log"

# Avoid duplicate file handlers if cell is re-run
if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve() for h in logger.handlers):
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(fh)

logger.info("Persisted run log to: %s", log_file.resolve())

# Save a compact JSON summary alongside the proxy dataset for report reference
summary_payload = {
    "proxy_rule": "Q1Q2 (High/Severe congestion AND (Q1: Rain/Snow/Thunderstorm/Squall OR Q2: Fog/Mist/Smoke))",
    "source_dataset": str(input_path.resolve()),
    "output_dataset": str(output_path.resolve()),
    "total_rows": int(total_rows),
    "high_severe_congestion_rows": int(n_high_cong),
    "q1_weather_rows": int(n_q1),
    "q2_weather_rows": int(n_q2),
    "risky_weather_rows": int(n_risky_w),
    "high_risk_1_rows": int(n_pos),
    "high_risk_1_pct": round(100 * n_pos / total_rows, 2),
    "high_risk_0_rows": int(n_neg),
    "high_risk_0_pct": round(100 * n_neg / total_rows, 2),
}

summary_path = output_path.with_name("Traffic_Volume_HighRisk_Q1Q2_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, indent=2)

logger.info("Saved Q1Q2 summary JSON to: %s", summary_path.resolve())


# In[ ]:




