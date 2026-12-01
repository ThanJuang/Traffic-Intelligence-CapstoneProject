#!/usr/bin/env python
# coding: utf-8

# In[10]:


from pathlib import Path  # Handle file paths cleanly across operating systems
import logging  # Log dataset load status and checks consistently
import matplotlib.pyplot as plt  # Create visualizations of the engineered dataset
import numpy as np  # Perform numerical operations and array checks
import pandas as pd  # Load and inspect tabular ML-ready dataset

#vizfirstcellv2
log_path = Path("logs/pipeline.log")  # Or Path("capstone_part2/pipeline.log")
log_path.parent.mkdir(parents=True, exist_ok=True)

formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("traffic_viz")
logger.setLevel(logging.INFO)
logger.propagate = False

if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
    _sh = logging.StreamHandler()
    _sh.setLevel(logging.INFO)
    _sh.setFormatter(formatter)
    logger.addHandler(_sh)

if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path.resolve() for h in logger.handlers):
    _fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    _fh.setLevel(logging.INFO)
    _fh.setFormatter(formatter)
    logger.addHandler(_fh)

# Set consistent Matplotlib visual styling
plt.rcParams["figure.figsize"] = (12, 5)  # Default figure dimensions
plt.rcParams["axes.grid"] = True  # Subtle gridlines for easier reading
plt.rcParams["grid.alpha"] = 0.25  # Keep gridlines light and unobtrusive

# Load engineered dataset from data/Traffic_Volume_MLTraining_Ready.csv (fallback to parquet)
csv_path = Path("data/Traffic_Volume_MLTraining_Ready.csv")  # Primary CSV path in lowercase 'data' folder
parquet_path = Path("ml_training_ready.parquet")  # Fallback Parquet file if CSV isn't found

if csv_path.exists():  # Load exported CSV when present
    df = pd.read_csv(csv_path)  # Read ML training-ready CSV into DataFrame
    loaded_from = str(csv_path)  # Record source path for logging
elif parquet_path.exists():  # Fallback to Parquet file if needed
    df = pd.read_parquet(parquet_path)  # Read ML training-ready Parquet into DataFrame
    loaded_from = str(parquet_path)  # Record fallback source path
else:  # Raise clear error if neither file is found in working directory
    raise FileNotFoundError(
        "Could not find 'data/Traffic_Volume_MLTraining_Ready.csv' or 'ml_training_ready.parquet'. "
        "Check your current working directory."
    )

# Enforce ordered categorical dtype for congestion_4tier after CSV round-trip
tier_order = ["Free-Flow", "Moderate", "Heavy", "Severe"]  # Expected 4-tier congestion order
if "congestion_4tier" in df.columns:  # Ensure congestion_4tier preserves tier ordering
    df["congestion_4tier"] = pd.Categorical(
        df["congestion_4tier"],
        categories=tier_order,
        ordered=True,
    )

logger.info(
    "Loaded engineered dataset from '%s': %d rows and %d columns",
    loaded_from,
    len(df),
    len(df.columns),
)
logger.debug("Columns (%d): %s", len(df.columns), list(df.columns))  # Detailed column list at DEBUG level


# In[2]:


import matplotlib.pyplot as plt  # Plot multi-panel visualizations of engineered features
import numpy as np  # Compute numerical aggregations and percentiles
import pandas as pd  # Inspect DataFrame columns and group summaries


def plot_engineered_dataset_overview(df: pd.DataFrame) -> None:  # Visualize traffic, congestion_4tier, and weather features
    logger.info("Generating engineered dataset overview plots for (%d, %d)", len(df), len(df.columns))  # Log start at INFO

    out = df.copy()  # Copy DataFrame so no accidental in-place edits occur

    # Resolve hour column if present, or derive from timestamp/date_time column if available
    if "hour" in out.columns:  # Use existing hour column directly
        hour_series = pd.to_numeric(out["hour"], errors="coerce")
    else:  # Check common timestamp/date_time column names
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in out.columns), None)
        hour_series = pd.to_datetime(out[ts_col], errors="coerce").dt.hour if ts_col else None

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))  # 2x2 layout for key engineered patterns

    # Panel 1 (Top-Left): Mean & IQR of traffic_volume across hours (or histogram fallback)
    ax1 = axes[0, 0]
    if "traffic_volume" in out.columns and hour_series is not None:
        hourly = (
            out.assign(_hour=hour_series)
            .dropna(subset=["_hour", "traffic_volume"])
            .groupby("_hour", observed=False)["traffic_volume"]
            .agg(
                mean="mean",
                q25=lambda s: np.percentile(s, 25),
                q75=lambda s: np.percentile(s, 75),
            )
            .sort_index()
        )
        ax1.plot(hourly.index, hourly["mean"], marker="o", linewidth=2, color="#1565C0", label="Mean traffic_volume")
        ax1.fill_between(hourly.index, hourly["q25"], hourly["q75"], color="#90CAF9", alpha=0.4, label="IQR (25th–75th)")
        ax1.set_title("Traffic Volume by Hour of Day")
        ax1.set_xlabel("Hour of Day")
        ax1.set_ylabel("traffic_volume")
        ax1.set_xticks(range(0, 24, 2))
        ax1.legend(loc="upper left", fontsize=8)
    elif "traffic_volume" in out.columns:
        ax1.hist(out["traffic_volume"].dropna(), bins=40, color="#64B5F6", edgecolor="white")
        ax1.set_title("Traffic Volume Distribution")
        ax1.set_xlabel("traffic_volume")
        ax1.set_ylabel("Row Count")
    else:
        ax1.set_title("traffic_volume not found")

    # Panel 2 (Top-Right): Stacked proportion of congestion_4tier by hour (or overall bar counts)
    ax2 = axes[0, 1]
    tier_order = ["Free-Flow", "Moderate", "Heavy", "Severe"]
    tier_colors = {
        "Free-Flow": "#4FC3F7",
        "Moderate": "#81C784",
        "Heavy": "#FFB74D",
        "Severe": "#E57373",
    }
    if "congestion_4tier" in out.columns and hour_series is not None:
        ctab = pd.crosstab(
            hour_series,
            out["congestion_4tier"],
            normalize="index",
        ).reindex(columns=[t for t in tier_order if t in out["congestion_4tier"].astype(str).unique()])
        ctab = ctab.sort_index() * 100.0
        bottom = np.zeros(len(ctab))
        for tier in ctab.columns:
            vals = ctab[tier].fillna(0).to_numpy()
            ax2.bar(ctab.index, vals, bottom=bottom, width=0.8, color=tier_colors.get(tier, "#90A4AE"), label=tier)
            bottom += vals
        ax2.set_title("Congestion 4-Tier Share (%) by Hour")
        ax2.set_xlabel("Hour of Day")
        ax2.set_ylabel("Share of Hours (%)")
        ax2.set_xticks(range(0, 24, 2))
        ax2.set_ylim(0, 100)
        ax2.legend(loc="upper right", fontsize=8, ncol=2)
    elif "congestion_4tier" in out.columns:
        counts = out["congestion_4tier"].value_counts().reindex(tier_order)
        ax2.bar(counts.index.astype(str), counts.values, color=[tier_colors[t] for t in tier_order])
        ax2.set_title("Congestion 4-Tier Counts")
        ax2.set_ylabel("Row Count")
    else:
        ax2.set_title("congestion_4tier not found")

    # Panel 3 (Bottom-Left): Temperature in Celsius (temp_c) distribution
    ax3 = axes[1, 0]
    if "temp_c" in out.columns:
        temp_vals = out["temp_c"].dropna()
        ax3.hist(temp_vals, bins=35, color="#FF8A65", edgecolor="white", alpha=0.9)
        ax3.axvline(temp_vals.mean(), color="#BF360C", linestyle="--", linewidth=1.6, label=f"Mean: {temp_vals.mean():.1f}°C")
        ax3.set_title("Temperature Distribution (°C)")
        ax3.set_xlabel("temp_c (°C)")
        ax3.set_ylabel("Row Count")
        ax3.legend(fontsize=8)
    else:
        ax3.set_title("temp_c not found")

    # Panel 4 (Bottom-Right): Log1p + Min-Max scaled rain/snow (or clouds_all_z)
    ax4 = axes[1, 1]
    precip_cols = [c for c in ["rain_1h_log1p_01", "snow_1h_log1p_01"] if c in out.columns]
    if precip_cols:
        for col in precip_cols:
            non_zero = out.loc[out[col] > 0, col].dropna()
            ax4.hist(
                non_zero if len(non_zero) > 0 else out[col].dropna(),
                bins=30,
                alpha=0.65,
                label=f"{col} (non-zero: {len(non_zero):,})",
            )
        ax4.set_title("Scaled Precipitation (Log1p + Min-Max)")
        ax4.set_xlabel("Scaled Value [0, 1]")
        ax4.set_ylabel("Row Count")
        ax4.legend(fontsize=8)
    elif "clouds_all_z" in out.columns:
        ax4.hist(out["clouds_all_z"].dropna(), bins=35, color="#7986CB", edgecolor="white")
        ax4.set_title("Cloud Cover Z-Score (clouds_all_z)")
        ax4.set_xlabel("clouds_all_z")
        ax4.set_ylabel("Row Count")
    else:
        ax4.set_title("No scaled precip/cloud column found")

    logger.debug("Plotted columns present: %s", [c for c in ["traffic_volume", "congestion_4tier", "temp_c", "rain_1h_log1p_01", "snow_1h_log1p_01", "clouds_all_z"] if c in out.columns])  # Log column match at DEBUG

    plt.tight_layout()  # Prevent overlapping labels across panels
    plt.show()  # Render 2x2 overview in notebook


plot_engineered_dataset_overview(df)  # Run 2x2 overview visualization on loaded DataFrame


# In[3]:


import matplotlib.pyplot as plt  # Plot weather vs. congestion and weekday vs. weekend+holiday comparisons
import numpy as np  # Compute percentages, quantiles, and stacked bar baselines
import pandas as pd  # Group, cross-tabulate, and summarize engineered traffic features


def _resolve_hour_and_dow(df: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:  # Extract hour and dayofweek safely
    if "hour" in df.columns:
        hour_s = pd.to_numeric(df["hour"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in df.columns), None)
        hour_s = pd.to_datetime(df[ts_col], errors="coerce").dt.hour if ts_col else None

    if "dayofweek" in df.columns:
        dow_s = pd.to_numeric(df["dayofweek"], errors="coerce")
    elif "day_of_week" in df.columns:
        dow_s = pd.to_numeric(df["day_of_week"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in df.columns), None)
        dow_s = pd.to_datetime(df[ts_col], errors="coerce").dt.dayofweek if ts_col else None

    return hour_s, dow_s


def _resolve_day_type(df: pd.DataFrame, dow_s: pd.Series | None) -> pd.Series | None:  # Label Weekday vs. Weekend+Holiday
    if dow_s is None:
        return None

    is_weekend = dow_s >= 5  # Saturday (5) and Sunday (6)
    is_holiday = pd.Series(False, index=df.index, dtype=bool)

    if "holiday" in df.columns:  # Handle boolean, numeric flag, or string holiday names
        hol_col = df["holiday"]
        if pd.api.types.is_bool_dtype(hol_col):
            is_holiday = hol_col.fillna(False)
        elif pd.api.types.is_numeric_dtype(hol_col):
            is_holiday = hol_col.fillna(0) != 0
        else:
            hol_str = hol_col.astype(str).str.strip().str.lower()
            is_holiday = ~hol_str.isin(["", "none", "nan", "no holiday", "normal", "false", "0"])
    elif "is_holiday" in df.columns:
        is_holiday = pd.to_numeric(df["is_holiday"], errors="coerce").fillna(0) != 0

    return np.where(is_weekend | is_holiday, "Weekend + Holiday", "Weekday (Non-Holiday)")


def plot_weather_and_daytype_impact(df: pd.DataFrame) -> None:  # Visualize weather impact on congestion & weekday vs. weekend+holiday
    logger.info("Analyzing weather impact on congestion and Weekday vs. Weekend+Holiday on (%d, %d)", len(df), len(df.columns))  # Log start at INFO

    out = df.copy()  # Copy DataFrame so no in-place mutations occur
    tier_order = ["Free-Flow", "Moderate", "Heavy", "Severe"]  # Ordered 4-tier congestion categories
    tier_colors = {
        "Free-Flow": "#4FC3F7",
        "Moderate": "#81C784",
        "Heavy": "#FFB74D",
        "Severe": "#E57373",
    }

    hour_s, dow_s = _resolve_hour_and_dow(out)  # Resolve hour and day-of-week series
    day_type_s = _resolve_day_type(out, dow_s)  # Resolve Weekday vs. Weekend+Holiday label
    weather_col = next(
        (c for c in ["weather_main", "weather_group", "weather_category", "weather_description"] if c in out.columns),
        None,
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))  # 2x2 grid covering weather congestion & weekday vs. weekend+holiday

    # 1. Top-Left: Congestion 4-Tier Share (%) across top weather conditions
    ax1 = axes[0, 0]
    if "congestion_4tier" in out.columns and weather_col is not None:
        top_w = out[weather_col].value_counts().head(7).index
        sub_w = out[out[weather_col].isin(top_w)]
        ctab_w = pd.crosstab(sub_w[weather_col], sub_w["congestion_4tier"], normalize="index")
        cols_w = [t for t in tier_order if t in ctab_w.columns]
        ctab_w = ctab_w[cols_w].loc[top_w] * 100.0
        bottom_w = np.zeros(len(ctab_w))
        for tier in cols_w:
            vals = ctab_w[tier].fillna(0).to_numpy()
            ax1.bar(ctab_w.index.astype(str), vals, bottom=bottom_w, width=0.65, color=tier_colors[tier], label=tier)
            bottom_w += vals
        ax1.set_title(f"Congestion 4-Tier Share (%) by {weather_col}")
        ax1.set_xlabel(weather_col)
        ax1.set_ylabel("Share of Observations (%)")
        ax1.set_ylim(0, 100)
        ax1.tick_params(axis="x", rotation=25)
        ax1.legend(loc="upper right", fontsize=8, ncol=2)

        # Log weather summary table (counts, mean volume, Heavy+Severe %)
        if "traffic_volume" in out.columns:
            w_summary = (
                sub_w.assign(_is_hs=sub_w["congestion_4tier"].isin(["Heavy", "Severe"]))
                .groupby(weather_col, observed=False)
                .agg(
                    rows=("traffic_volume", "count"),
                    mean_vol=("traffic_volume", "mean"),
                    heavy_severe_pct=("_is_hs", lambda s: s.mean() * 100.0),
                )
                .loc[top_w]
            )
            logger.info("Weather congestion summary:\n%s", w_summary.round(2).to_string())
    else:
        ax1.set_title("Weather or congestion_4tier column not found")

    # 2. Top-Right: Mean traffic_volume by weather condition (sorted)
    ax2 = axes[0, 1]
    if "traffic_volume" in out.columns and weather_col is not None:
        top_w = out[weather_col].value_counts().head(7).index
        w_vol = (
            out[out[weather_col].isin(top_w)]
            .groupby(weather_col, observed=False)["traffic_volume"]
            .mean()
            .loc[top_w]
            .sort_values(ascending=True)
        )
        ax2.barh(w_vol.index.astype(str), w_vol.values, color="#5C6BC0")
        ax2.set_title(f"Mean Traffic Volume by {weather_col}")
        ax2.set_xlabel("Mean traffic_volume")
        ax2.set_ylabel(weather_col)
    else:
        ax2.set_title("traffic_volume or weather column not found")

    # 3. Bottom-Left: Weekday (Non-Holiday) vs. Weekend + Holiday hourly traffic_volume
    ax3 = axes[1, 0]
    if "traffic_volume" in out.columns and hour_s is not None and day_type_s is not None:
        dt_df = out.assign(_hour=hour_s, _day_type=day_type_s).dropna(subset=["_hour", "_day_type", "traffic_volume"])
        dt_hourly = dt_df.groupby(["_day_type", "_hour"], observed=False)["traffic_volume"].mean().unstack(0)
        palette_dt = {"Weekday (Non-Holiday)": "#1565C0", "Weekend + Holiday": "#EF6C00"}
        marker_dt = {"Weekday (Non-Holiday)": "o", "Weekend + Holiday": "s"}
        for grp in dt_hourly.columns:
            ax3.plot(
                dt_hourly.index,
                dt_hourly[grp],
                marker=marker_dt.get(grp, "o"),
                linewidth=2,
                color=palette_dt.get(grp, "#2E7D32"),
                label=grp,
            )
        ax3.set_title("Hourly Traffic Volume: Weekday vs. Weekend + Holiday")
        ax3.set_xlabel("Hour of Day")
        ax3.set_ylabel("Mean traffic_volume")
        ax3.set_xticks(range(0, 24, 2))
        ax3.legend(fontsize=8)

        # Log overall comparison between Weekday vs. Weekend+Holiday
        dt_stats = dt_df.groupby("_day_type", observed=False)["traffic_volume"].agg(
            rows="count", mean="mean", median="median", std="std"
        )
        logger.info("Weekday vs. Weekend+Holiday volume stats:\n%s", dt_stats.round(2).to_string())
    else:
        ax3.set_title("Could not resolve hour or Weekday/Weekend+Holiday columns")

    # 4. Bottom-Right: Congestion 4-Tier Share (%) for Weekday vs. Weekend + Holiday
    ax4 = axes[1, 1]
    if "congestion_4tier" in out.columns and day_type_s is not None:
        dt_cong = pd.crosstab(day_type_s, out["congestion_4tier"], normalize="index")
        cols_dt = [t for t in tier_order if t in dt_cong.columns]
        dt_cong = dt_cong[cols_dt] * 100.0
        bottom_dt = np.zeros(len(dt_cong))
        for tier in cols_dt:
            vals = dt_cong[tier].fillna(0).to_numpy()
            ax4.bar(dt_cong.index.astype(str), vals, bottom=bottom_dt, width=0.5, color=tier_colors[tier], label=tier)
            bottom_dt += vals
        ax4.set_title("Congestion 4-Tier Share (%): Weekday vs. Weekend + Holiday")
        ax4.set_xlabel("Day Type")
        ax4.set_ylabel("Share of Observations (%)")
        ax4.set_ylim(0, 100)
        ax4.legend(loc="upper right", fontsize=8, ncol=2)
    else:
        ax4.set_title("congestion_4tier or day_type not found")

    logger.debug("Weather column used: %s | Has holiday col: %s", weather_col, "holiday" in out.columns or "is_holiday" in out.columns)  # Log inspection details at DEBUG
    plt.tight_layout()  # Prevent overlapping labels across panels
    plt.show()  # Render 2x2 analysis figure


plot_weather_and_daytype_impact(df)  # Run weather & weekday vs. weekend+holiday plots


# In[5]:


import matplotlib.pyplot as plt  # Plot hourly traffic volume comparison line chart
import numpy as np  # Build group labels cleanly
import pandas as pd  # Inspect columns and aggregate hourly traffic volume


def plot_weekday_vs_weekend_holiday_hourly(df: pd.DataFrame) -> None:  # Plot Weekdays (dark blue) vs. Holiday + Weekend (orange)
    out = df.copy()  # Avoid modifying input DataFrame in place

    # Check candidate day-of-week and holiday columns so we see what exists in df
    candidate_dow_cols = [c for c in ["dayofweek", "day_of_week", "dow", "weekday"] if c in out.columns]
    candidate_hol_cols = [c for c in ["holiday", "is_holiday", "holidays"] if c in out.columns]
    logger.info("Candidate DOW cols: %s | Candidate holiday cols: %s", candidate_dow_cols, candidate_hol_cols)

    if candidate_hol_cols:
        hol_c = candidate_hol_cols[0]
        logger.info("Sample unique values in '%s': %s", hol_c, out[hol_c].unique()[:10])

    # Resolve hour of day
    if "hour" in out.columns:
        hour_s = pd.to_numeric(out["hour"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in out.columns), None)
        hour_s = pd.to_datetime(out[ts_col], errors="coerce").dt.hour if ts_col else None

    # Resolve day of week (0=Monday .. 6=Sunday)
    if "dayofweek" in out.columns:
        dow_s = pd.to_numeric(out["dayofweek"], errors="coerce")
    elif "day_of_week" in out.columns:
        dow_s = pd.to_numeric(out["day_of_week"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in out.columns), None)
        dow_s = pd.to_datetime(out[ts_col], errors="coerce").dt.dayofweek if ts_col else None

    if "traffic_volume" not in out.columns or hour_s is None or dow_s is None:
        raise ValueError("Required columns ('traffic_volume', hour, and day-of-week/timestamp) not found.")

    # Handle 0..6 (Mon=0..Sun=6) or 1..7 (Mon=1..Sun=7) safely
    max_dow = dow_s.dropna().max()
    is_weekend = (dow_s >= 6) if max_dow == 7 else (dow_s >= 5)

    # Treat missing/empty/"none"/"no holiday" as non-holiday; anything else as holiday
    is_holiday = pd.Series(False, index=out.index, dtype=bool)
    if candidate_hol_cols:
        hol_col = out[candidate_hol_cols[0]]
        if pd.api.types.is_bool_dtype(hol_col):
            is_holiday = hol_col.fillna(False)
        elif pd.api.types.is_numeric_dtype(hol_col):
            is_holiday = hol_col.fillna(0) != 0
        else:
            hol_str = hol_col.fillna("").astype(str).str.strip().str.lower()
            is_holiday = ~hol_str.isin(["", "none", "nan", "nat", "no holiday", "normal", "false", "0", "0.0"])

    day_group = np.where(is_weekend | is_holiday, "Holiday + Weekend", "Weekdays")
    logger.info("Group row counts -> %s", pd.Series(day_group).value_counts().to_dict())

    plot_df = (
        out.assign(_hour=hour_s, _group=day_group)
        .dropna(subset=["_hour", "_group", "traffic_volume"])
        .groupby(["_hour", "_group"], observed=False)["traffic_volume"]
        .mean()
        .unstack("_group")
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))  # Standalone figure for this chart

    if "Weekdays" in plot_df.columns:
        ax.plot(
            plot_df.index,
            plot_df["Weekdays"],
            marker="o",
            linewidth=2.2,
            color="#0D47A1",  # Dark blue line for weekdays
            label="Weekdays",
        )

    if "Holiday + Weekend" in plot_df.columns:
        ax.plot(
            plot_df.index,
            plot_df["Holiday + Weekend"],
            marker="s",
            linewidth=2.2,
            color="#EF6C00",  # Orange line for holiday + weekends
            label="Holiday + Weekend",
        )

    ax.set_title("Hourly Traffic Volume: Weekdays vs. Holiday + Weekend")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean traffic_volume")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.show()


plot_weekday_vs_weekend_holiday_hourly(df)  # Render 2-line chart with group count log


# In[7]:


import matplotlib.pyplot as plt  # Plot 2x2 grid of C4TW, C4TH, WDWE, and TVHD
import numpy as np  # Compute quantiles, group masks, and stacked bar heights
import pandas as pd  # Group, aggregate, and cross-tabulate traffic features


def plot_four_grid(df: pd.DataFrame, top_n_weather: int = 7) -> plt.Figure:
    logger.info("Plotting 2x2 grid (C4TW, C4TH, WDWE, TVHD) on (%d, %d)", len(df), len(df.columns))

    out = df.copy()  # Avoid modifying caller DataFrame in place
    tier_order = ["Free-Flow", "Moderate", "Heavy", "Severe"]
    tier_colors = {
        "Free-Flow": "#4FC3F7",
        "Moderate": "#81C784",
        "Heavy": "#FFB74D",
        "Severe": "#E57373",
    }

    # Resolve hour of day
    if "hour" in out.columns:
        hour_s = pd.to_numeric(out["hour"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in out.columns), None)
        hour_s = pd.to_datetime(out[ts_col], errors="coerce").dt.hour if ts_col else None

    # Resolve day of week (0=Mon..6=Sun or 1=Mon..7=Sun)
    if "dayofweek" in out.columns:
        dow_s = pd.to_numeric(out["dayofweek"], errors="coerce")
    elif "day_of_week" in out.columns:
        dow_s = pd.to_numeric(out["day_of_week"], errors="coerce")
    else:
        ts_col = next((c for c in ["date_time", "dt_iso", "timestamp"] if c in out.columns), None)
        dow_s = pd.to_datetime(out[ts_col], errors="coerce").dt.dayofweek if ts_col else None

    weather_col = next(
        (c for c in ["weather_main", "weather_group", "weather_category", "weather_description"] if c in out.columns),
        None,
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5))

    # Top-Left: C4TW — Congestion 4-Tier Share (%) by Weather Condition
    ax_c4tw = axes[0, 0]
    if "congestion_4tier" in out.columns and weather_col is not None:
        top_w = out[weather_col].value_counts().head(top_n_weather).index
        sub_w = out[out[weather_col].isin(top_w)]
        ctab_w = pd.crosstab(sub_w[weather_col], sub_w["congestion_4tier"], normalize="index")
        cols_w = [t for t in tier_order if t in ctab_w.columns]
        ctab_w = ctab_w[cols_w].loc[top_w] * 100.0
        bottom_w = np.zeros(len(ctab_w))
        for tier in cols_w:
            vals = ctab_w[tier].fillna(0).to_numpy()
            ax_c4tw.bar(ctab_w.index.astype(str), vals, bottom=bottom_w, width=0.65, color=tier_colors[tier], label=tier)
            bottom_w += vals
        ax_c4tw.set_title(f"C4TW: Congestion 4-Tier Share (%) by {weather_col}")
        ax_c4tw.set_xlabel(weather_col)
        ax_c4tw.set_ylabel("Share of Observations (%)")
        ax_c4tw.set_ylim(0, 100)
        ax_c4tw.tick_params(axis="x", rotation=25)
        ax_c4tw.legend(loc="upper right", fontsize=8, ncol=2)
    else:
        ax_c4tw.set_title("C4TW: Missing required columns")

    # Top-Right: C4TH — Congestion 4-Tier Share (%) by Hour
    ax_c4th = axes[0, 1]
    if "congestion_4tier" in out.columns and hour_s is not None:
        ctab_h = pd.crosstab(hour_s, out["congestion_4tier"], normalize="index")
        cols_h = [t for t in tier_order if t in ctab_h.columns]
        ctab_h = ctab_h[cols_h].sort_index() * 100.0
        bottom_h = np.zeros(len(ctab_h))
        for tier in cols_h:
            vals = ctab_h[tier].fillna(0).to_numpy()
            ax_c4th.bar(ctab_h.index, vals, bottom=bottom_h, width=0.8, color=tier_colors[tier], label=tier)
            bottom_h += vals
        ax_c4th.set_title("C4TH: Congestion 4-Tier Share (%) by Hour")
        ax_c4th.set_xlabel("Hour of Day")
        ax_c4th.set_ylabel("Share of Hours (%)")
        ax_c4th.set_xticks(range(0, 24, 2))
        ax_c4th.set_ylim(0, 100)
        ax_c4th.legend(loc="upper right", fontsize=8, ncol=2)
    else:
        ax_c4th.set_title("C4TH: Missing required columns")

    # Bottom-Left: WDWE — Hourly Traffic Volume: Weekdays vs. Holiday + Weekend
    ax_wdwe = axes[1, 0]
    if "traffic_volume" in out.columns and hour_s is not None and dow_s is not None:
        max_dow = dow_s.dropna().max()
        is_weekend = (dow_s >= 6) if max_dow == 7 else (dow_s >= 5)

        candidate_hol_cols = [c for c in ["holiday", "is_holiday", "holidays"] if c in out.columns]
        is_holiday = pd.Series(False, index=out.index, dtype=bool)
        if candidate_hol_cols:
            hol_col = out[candidate_hol_cols[0]]
            if pd.api.types.is_bool_dtype(hol_col):
                is_holiday = hol_col.fillna(False)
            elif pd.api.types.is_numeric_dtype(hol_col):
                is_holiday = hol_col.fillna(0) != 0
            else:
                hol_str = hol_col.fillna("").astype(str).str.strip().str.lower()
                is_holiday = ~hol_str.isin(["", "none", "nan", "nat", "no holiday", "normal", "false", "0", "0.0"])

        day_group = np.where(is_weekend | is_holiday, "Holiday + Weekend", "Weekdays")
        wdwe_df = (
            out.assign(_hour=hour_s, _group=day_group)
            .dropna(subset=["_hour", "_group", "traffic_volume"])
            .groupby(["_hour", "_group"], observed=False)["traffic_volume"]
            .mean()
            .unstack("_group")
            .sort_index()
        )
        if "Weekdays" in wdwe_df.columns:
            ax_wdwe.plot(wdwe_df.index, wdwe_df["Weekdays"], marker="o", linewidth=2.2, color="#0D47A1", label="Weekdays")
        if "Holiday + Weekend" in wdwe_df.columns:
            ax_wdwe.plot(wdwe_df.index, wdwe_df["Holiday + Weekend"], marker="s", linewidth=2.2, color="#EF6C00", label="Holiday + Weekend")
        ax_wdwe.set_title("WDWE: Hourly Traffic Volume — Weekdays vs. Holiday + Weekend")
        ax_wdwe.set_xlabel("Hour of Day")
        ax_wdwe.set_ylabel("Mean traffic_volume")
        ax_wdwe.set_xticks(range(0, 24, 2))
        ax_wdwe.legend(fontsize=8)
    else:
        ax_wdwe.set_title("WDWE: Missing required columns")

    # Bottom-Right: TVHD — Traffic Volume by Hour of Day (Mean + IQR)
    ax_tvhd = axes[1, 1]
    if "traffic_volume" in out.columns and hour_s is not None:
        hourly_vol = (
            out.assign(_hour=hour_s)
            .dropna(subset=["_hour", "traffic_volume"])
            .groupby("_hour", observed=False)["traffic_volume"]
            .agg(
                mean="mean",
                q25=lambda s: np.percentile(s, 25),
                q75=lambda s: np.percentile(s, 75),
            )
            .sort_index()
        )
        ax_tvhd.plot(hourly_vol.index, hourly_vol["mean"], marker="o", linewidth=2.2, color="#1565C0", label="Mean traffic_volume")
        ax_tvhd.fill_between(hourly_vol.index, hourly_vol["q25"], hourly_vol["q75"], color="#90CAF9", alpha=0.4, label="IQR (25th–75th)")
        ax_tvhd.set_title("TVHD: Traffic Volume by Hour of Day")
        ax_tvhd.set_xlabel("Hour of Day")
        ax_tvhd.set_ylabel("traffic_volume")
        ax_tvhd.set_xticks(range(0, 24, 2))
        ax_tvhd.legend(loc="upper left", fontsize=8)
    else:
        ax_tvhd.set_title("TVHD: Missing required columns")

    logger.debug("Rendered 2x2 grid: TL=C4TW, TR=C4TH, BL=WDWE, BR=TVHD")
    fig.tight_layout()
    plt.show()
    return fig


fig_grid = plot_four_grid(df)


# In[9]:


from pathlib import Path  # Handle output folder paths cleanly
import logging  # Emit INFO confirmation logs when saving files
import matplotlib.pyplot as plt  # Save Matplotlib figure to disk

logger = logging.getLogger("traffic_viz")  # Match your notebook logger


def save_figure_with_log(
    fig: plt.Figure,
    output_path: str | Path,
    dpi: int = 300,
    bbox_inches: str = "tight",
) -> Path:  # Save figure and log exact path at INFO level
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    resolved_path = path.resolve()
    logger.info("Saved figure to '%s' (%.1f KB)", resolved_path, resolved_path.stat().st_size / 1024)
    return resolved_path


output_dir = Path("reports/figures")
grid_path = save_figure_with_log(fig_grid, output_dir / "report_4panel_C4TW_C4TH_WDWE_TVHD.png", dpi=300)


# In[11]:


#checklogsv1
from pathlib import Path
import shutil

src_log = Path("logs/pipeline.log")
dst_log = Path("capstone_part2/pipeline.log")

assert src_log.exists(), f"Missing {src_log}"
dst_log.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src_log, dst_log)

lines = dst_log.read_text(encoding="utf-8").splitlines()
print(f"Total lines in {dst_log}: {len(lines)}\n")
print("Last 25 lines:")
for line in lines[-25:]:
    print(line)


# In[ ]:




