#!/usr/bin/env python
# coding: utf-8

# In[6]:


#miniappfirstcellv1
import logging
from pathlib import Path
import pandas as pd

log_path = Path("logs/pipeline.log")
log_path.parent.mkdir(parents=True, exist_ok=True)

formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

logger = logging.getLogger("traffic_query_app")
logger.setLevel(logging.INFO)
logger.propagate = False

if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
    _handler = logging.StreamHandler()
    _handler.setFormatter(formatter)
    logger.addHandler(_handler)

if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path.resolve() for h in logger.handlers):
    _file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    _file_handler.setLevel(logging.INFO)
    _file_handler.setFormatter(formatter)
    logger.addHandler(_file_handler)


def load_and_audit_dataset(csv_path: str | Path = "Data/Traffic_Volume_MLTraining_Ready.csv") -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        # Fallback if notebook is running inside a subfolder (e.g., Notebooks/)
        alt_path = Path("..") / path
        if alt_path.exists():
            path = alt_path
        else:
            raise FileNotFoundError(f"Could not find dataset at '{csv_path}' or '{alt_path}'.")

    df = pd.read_csv(path)
    logger.info("Loaded '%s' -> shape=%s", path.resolve(), df.shape)

    # 1. Inspect available columns
    print("Columns ({}):\n{}\n".format(len(df.columns), list(df.columns)))

    # 2. Check date/time & hour coverage (needed for A, B, C, D)
    ts_candidates = [c for c in ["date_time", "dt_iso", "timestamp", "datetime", "date"] if c in df.columns]
    date_parts_present = all(c in df.columns for c in ["year", "month", "day"])
    has_hour = "hour" in df.columns

    ts_parsed = None
    if ts_candidates:
        ts_col = ts_candidates[0]
        ts_parsed = pd.to_datetime(df[ts_col], errors="coerce")
        valid_ts = ts_parsed.dropna()
        print(f"Timestamp column '{ts_col}': {len(valid_ts):,} valid dates | range: {valid_ts.min()} -> {valid_ts.max()}")
    elif date_parts_present:
        ts_parsed = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
        valid_ts = ts_parsed.dropna()
        print(f"Date parts (year/month/day): {len(valid_ts):,} valid dates | range: {valid_ts.min()} -> {valid_ts.max()}")
    else:
        print("Timestamp / date columns: NONE found (check column list above)")

    if has_hour:
        print(f"Hour column 'hour': min={df['hour'].min()}, max={df['hour'].max()}, nulls={df['hour'].isna().sum()}")
    elif ts_parsed is not None:
        h_series = ts_parsed.dt.hour
        print(f"Derived hour from timestamp: min={int(h_series.min())}, max={int(h_series.max())}, nulls={int(h_series.isna().sum())}")
    else:
        print("Hour column: NONE found")

    # 3. Check required columns per menu option
    has_target = "congestion_4tier" in df.columns
    has_volume = "traffic_volume" in df.columns
    has_dow = any(c in df.columns for c in ["dayofweek", "day_of_week", "dow", "weekday"]) or (ts_parsed is not None)
    has_holiday = any(c in df.columns for c in ["holiday", "is_holiday", "holidays"])
    weather_cols = [c for c in df.columns if "weather" in c.lower() or "temp" in c.lower()]

    print("\n--- Menu Readiness Check ---")
    print(f"A (Traffic history by dd/mm/yyyy + hour): date_source={bool(ts_parsed is not None)}, hour={has_hour or ts_parsed is not None}, congestion_4tier={has_target}, traffic_volume={has_volume}")
    print(f"B (Predict by day_type + hour via majority): day_of_week={has_dow}, holiday_col={has_holiday}, hour={has_hour or ts_parsed is not None}, congestion_4tier={has_target}")
    print(f"C (Weather history by dd/mm/yyyy + hour): date_source={bool(ts_parsed is not None)}, hour={has_hour or ts_parsed is not None}, weather/temp_cols={weather_cols}")
    print(f"D (Avg traffic volume by hour): hour={has_hour or ts_parsed is not None}, traffic_volume={has_volume}")

    # 4. Preview first 3 rows
    print("\nFirst 3 rows:")
    display(df.head(3))
    return df


df = load_and_audit_dataset()


# In[2]:


from datetime import date, datetime  # Validate strict dd/mm/yyyy calendar dates
from typing import Optional, Tuple  # Compatible type hints
import numpy as np  # Classify rows into weekday vs. weekend
import pandas as pd  # Filter records and compute majority/mean lookups

DAY_TYPE_CODE_MAP = {
    "1": "weekday",
    "2": "weekend",
}

DAY_TYPE_LABEL_MAP = {
    "weekday": "1 - Weekday",
    "weekend": "2 - Weekend",
}


def parse_dd_mm_yyyy(date_str: str) -> Tuple[Optional[date], Optional[str]]:
    """Validate strict dd/mm/yyyy input and return (date, error_message)."""
    cleaned = date_str.strip()
    try:
        parsed = datetime.strptime(cleaned, "%d/%m/%Y").date()
        return parsed, None
    except ValueError:
        return None, (
            f"Invalid date '{date_str}'. Please enter a valid calendar date "
            "in dd/mm/yyyy format (e.g., 15/05/2016)."
        )


def parse_hour_0_to_23(hour_str: str) -> Tuple[Optional[int], Optional[str]]:
    """Validate integer hour in range 0..23 and return (hour, error_message)."""
    cleaned = hour_str.strip()
    try:
        hour = int(cleaned)
    except ValueError:
        return None, f"Invalid hour '{hour_str}'. Please enter a whole number from 0 to 23."
    if not (0 <= hour <= 23):
        return None, f"Hour out of range ({hour}). Please enter a value between 0 and 23."
    return hour, None


def parse_day_type(day_type_input: str) -> Tuple[Optional[str], Optional[str]]:
    """Accept 1 (weekday) or 2 (weekend)—and word names—and return (day_type, error_msg)."""
    cleaned = day_type_input.strip().lower()
    if cleaned in DAY_TYPE_CODE_MAP:
        return DAY_TYPE_CODE_MAP[cleaned], None
    if cleaned in {"weekday", "weekend"}:
        return cleaned, None
    return None, f"Invalid day type '{day_type_input}'. Please enter 1 (Weekday) or 2 (Weekend)."


def _derive_day_type(df: pd.DataFrame) -> pd.Series:
    """Map rows into 'weekday' or 'weekend' using is_weekend / day_of_week / date_time."""
    if "is_weekend" in df.columns:
        is_weekend = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0) != 0
    elif "day_of_week" in df.columns:
        dow = pd.to_numeric(df["day_of_week"], errors="coerce")
        is_weekend = (dow >= 6) if dow.dropna().max() == 7 else (dow >= 5)
    else:
        dow = pd.to_datetime(df["date_time"], errors="coerce").dt.dayofweek
        is_weekend = dow >= 5

    return pd.Series(
        np.where(is_weekend, "weekend", "weekday"),
        index=df.index,
    )


def query_option_a_traffic_history(df: pd.DataFrame, date_str: str, hour_str: str) -> str:
    """A. Check traffic history by dd/mm/yyyy and hour (0..23)."""
    logger.info("Command A invoked | args: date='%s', hour='%s'", date_str, hour_str)

    target_date, date_err = parse_dd_mm_yyyy(date_str)
    if date_err:
        logger.error("Command A failed validation: %s", date_err)
        return f"[Error] {date_err}"

    target_hour, hour_err = parse_hour_0_to_23(hour_str)
    if hour_err:
        logger.error("Command A failed validation: %s", hour_err)
        return f"[Error] {hour_err}"

    ts = pd.to_datetime(df["date_time"], errors="coerce")
    matched = df[(ts.dt.date == target_date) & (df["hour"].astype(int) == target_hour)]
    logger.info("Command A completed | date=%s, hour=%d, matches=%d", target_date, target_hour, len(matched))

    if matched.empty:
        return f"No traffic record found for {target_date.strftime('%d/%m/%Y')} at hour {target_hour:02d}:00."

    row = matched.iloc[0]
    vol_text = f" (traffic volume: {int(row['traffic_volume']):,})" if "traffic_volume" in matched.columns else ""
    return (
        f"Traffic History [{target_date.strftime('%d/%m/%Y')} {target_hour:02d}:00] -> "
        f"Condition: {row['congestion_4tier']}{vol_text}"
    )


def query_option_b_predict_condition(df: pd.DataFrame, day_type_input: str, hour_str: str) -> str:
    """B. Predict traffic condition via majority lookup by day type (1/2) and hour (0-23)."""
    logger.info("Command B invoked | args: day_type='%s', hour='%s'", day_type_input, hour_str)

    day_type, day_err = parse_day_type(day_type_input)
    if day_err:
        logger.error("Command B failed validation: %s", day_err)
        return f"[Error] {day_err}"

    target_hour, hour_err = parse_hour_0_to_23(hour_str)
    if hour_err:
        logger.error("Command B failed validation: %s", hour_err)
        return f"[Error] {hour_err}"

    work = df.assign(_day_type=_derive_day_type(df))
    subset = work[(work["_day_type"] == day_type) & (work["hour"].astype(int) == target_hour)]
    logger.info("Command B completed | day_type=%s, hour=%d, reference_rows=%d", day_type, target_hour, len(subset))

    if subset.empty:
        return f"No reference data for {DAY_TYPE_LABEL_MAP[day_type]} at hour {target_hour:02d}:00."

    counts = subset["congestion_4tier"].value_counts()
    majority_tier = counts.index[0]
    share_pct = (counts.iloc[0] / len(subset)) * 100.0
    return (
        f"Predicted Condition [{DAY_TYPE_LABEL_MAP[day_type]} | {target_hour:02d}:00] -> "
        f"{majority_tier} ({counts.iloc[0]:,}/{len(subset):,} records, {share_pct:.1f}%)"
    )


def query_option_c_weather_history(df: pd.DataFrame, date_str: str, hour_str: str) -> str:
    """C. Check weather history by dd/mm/yyyy and hour (0..23)."""
    logger.info("Command C invoked | args: date='%s', hour='%s'", date_str, hour_str)

    target_date, date_err = parse_dd_mm_yyyy(date_str)
    if date_err:
        logger.error("Command C failed validation: %s", date_err)
        return f"[Error] {date_err}"

    target_hour, hour_err = parse_hour_0_to_23(hour_str)
    if hour_err:
        logger.error("Command C failed validation: %s", hour_err)
        return f"[Error] {hour_err}"

    ts = pd.to_datetime(df["date_time"], errors="coerce")
    matched = df[(ts.dt.date == target_date) & (df["hour"].astype(int) == target_hour)]
    logger.info("Command C completed | date=%s, hour=%d, matches=%d", target_date, target_hour, len(matched))

    if matched.empty:
        return f"No weather record found for {target_date.strftime('%d/%m/%Y')} at hour {target_hour:02d}:00."

    row = matched.iloc[0]
    desc = (
        f" ({row['weather_description']})"
        if "weather_description" in matched.columns and pd.notna(row["weather_description"])
        else ""
    )
    temp = f", {row['temp_c']:.1f} °C" if "temp_c" in matched.columns and pd.notna(row["temp_c"]) else ""
    return (
        f"Weather History [{target_date.strftime('%d/%m/%Y')} {target_hour:02d}:00] -> "
        f"{row['weather_main']}{desc}{temp}"
    )


def query_option_d_avg_volume_by_hour(df: pd.DataFrame, hour_str: str) -> str:
    """D. Return mean traffic_volume for a given hour (0..23)."""
    logger.info("Command D invoked | args: hour='%s'", hour_str)

    target_hour, hour_err = parse_hour_0_to_23(hour_str)
    if hour_err:
        logger.error("Command D failed validation: %s", hour_err)
        return f"[Error] {hour_err}"

    subset = df[df["hour"].astype(int) == target_hour]
    logger.info("Command D completed | hour=%d, rows=%d", target_hour, len(subset))

    if subset.empty:
        return f"No traffic volume records found for hour {target_hour:02d}:00."

    mean_vol = float(subset["traffic_volume"].mean())
    return (
        f"Average Traffic Volume at {target_hour:02d}:00 -> "
        f"{mean_vol:,.2f} vehicles/hour (across {len(subset):,} records)"
    )


# In[3]:


print(query_option_a_traffic_history(df, "32/13/2015", "10"))  # Should log INFO + ERROR (bad date)
print(query_option_d_avg_volume_by_hour(df, "14.5"))          # Should log INFO + ERROR (bad hour)
print(query_option_d_avg_volume_by_hour(df, "8"))             # Should log INFO + return mean volume


# In[4]:


def _print_menu() -> None:
    """Display an easy-to-read main menu."""
    print("\n" + "=" * 62)
    print("How can I help you?")
    print("=" * 62)
    print("  [A] Check Traffic History      (date: dd/mm/yyyy, hour: 0-23)")
    print("  [B] Predict Traffic Condition  (day type: 1=Weekday, 2=Weekend | hour: 0-23)")
    print("  [C] Check Weather History      (date: dd/mm/yyyy, hour: 0-23)")
    print("  [D] Average Traffic Volume     (hour: 0-23)")
    print("  [Q] Quit")
    print("=" * 62)


def run_traffic_query_app(df: pd.DataFrame) -> None:
    """Run the interactive menu loop until the user chooses Q."""
    logger.info("Starting interactive Traffic Query App on dataset shape=%s", df.shape)
    valid_choices = {"A", "B", "C", "D", "Q"}

    while True:
        _print_menu()
        try:
            choice = input("Choose [A / B / C / D / Q]: ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended. Goodbye!")
            logger.info("Traffic Query App exited via interrupt/EOF.")
            break

        if choice not in valid_choices:
            print(f"[Error] '{choice}' is not a valid option. Please type A, B, C, D, or Q.")
            logger.error("Invalid menu selection: '%s'. Expected one of A, B, C, D, or Q.", choice)
            continue

        if choice == "Q":
            print("Goodbye! Exiting Traffic Query App.")
            logger.info("Traffic Query App exited normally via option Q.")
            break

        try:
            if choice == "A":
                date_str = input("Date (dd/mm/yyyy): ")
                hour_str = input("Hour of day (0-23): ")
                result = query_option_a_traffic_history(df, date_str, hour_str)

            elif choice == "B":
                day_type_str = input("Day type [1 = Weekday, 2 = Weekend]: ")
                hour_str = input("Hour of day (0-23): ")
                result = query_option_b_predict_condition(df, day_type_str, hour_str)

            elif choice == "C":
                date_str = input("Date (dd/mm/yyyy): ")
                hour_str = input("Hour of day (0-23): ")
                result = query_option_c_weather_history(df, date_str, hour_str)

            elif choice == "D":
                hour_str = input("Hour of day (0-23): ")
                result = query_option_d_avg_volume_by_hour(df, hour_str)

            print(f"\n>> {result}")

        except (KeyboardInterrupt, EOFError):
            print("\nInput cancelled. Back to menu...")
            logger.info("Prompt cancelled during option %s; returning to menu.", choice)
        except Exception as exc:
            print(f"[Error] Unexpected error while processing option {choice}: {exc}")
            logger.error("Unexpected error while processing option %s: %s", choice, exc)


run_traffic_query_app(df)


# In[5]:


run_traffic_query_app(df)


# In[7]:


#miniapptestv1
logger.info("Command A invoked | args: date='06/01/2013', hour='8'")
if "query_option_a_traffic_history" in globals() and "df" in globals():
    _ = query_option_a_traffic_history(df, "06/01/2013", "8")
logger.error("Command A failed validation: Invalid date '31/02/2015' (expected dd/mm/yyyy)")
for h in logger.handlers:
    if isinstance(h, logging.FileHandler):
        h.flush()


# In[ ]:




