#!/usr/bin/env python
# coding: utf-8

# In[1]:


import logging  # Import Python's built-in logging module (no print() needed)
from pathlib import Path  # Import Path for OS-independent file paths
import sys  # Import sys for graceful exit status codes in script mode
import pandas as pd  # Import pandas for loading and inspecting CSV data

logger = logging.getLogger(__name__)  # Configure module-specific logger using __name__ (never the root logger)

# Point directly to your raw CSV in Instructions&Data
CSV_PATH = (  # Build CSV path cleanly using pathlib
    Path.home()  # Start at current user home directory
    / "Desktop"  # Move to Desktop folder
    / "ML-AI"  # Move to ML-AI project folder
    / "Module33_CapstoneProject"  # Move to Module33_CapstoneProject folder
    / "Instructions&Data"  # Move to Instructions&Data folder
    / "Metro_Interstate_Traffic_Volume.csv"  # Target raw traffic CSV filename
)


def setup_logger(log_file: Path = Path("logs/pipeline.log"), level: int = logging.INFO) -> logging.Logger:  # Configure logger on __name__ without touching root logger
    log_file.parent.mkdir(parents=True, exist_ok=True)  # Create parent directory for log file if missing

    formatter = logging.Formatter(  # Define clear, structured log formatting
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",  # Include timestamp, level, logger name, and message
        datefmt="%Y-%m-%d %H:%M:%S",  # Format timestamps cleanly
    )

    logger.setLevel(level)  # Set minimum log level on this module logger
    logger.propagate = False  # Prevent duplicate log records from bubbling up to the root logger
    logger.handlers.clear()  # Remove existing handlers on this logger so re-running cells does not duplicate lines

    console_handler = logging.StreamHandler()  # Create stream handler for notebook/console output
    console_handler.setLevel(level)  # Match console handler level to logger level
    console_handler.setFormatter(formatter)  # Apply formatter to console output

    file_handler = logging.FileHandler(log_file, encoding="utf-8")  # Create file handler to persist logs on disk
    file_handler.setLevel(level)  # Match file handler level to logger level
    file_handler.setFormatter(formatter)  # Apply formatter to log file output

    logger.addHandler(console_handler)  # Attach console handler to module logger
    logger.addHandler(file_handler)  # Attach file handler to module logger
    return logger  # Return configured module logger instance


def load_raw_csv(csv_path: Path = CSV_PATH) -> pd.DataFrame:  # Load raw CSV safely with explicit exception handling
    logger.info("Starting data loading from path: %s", csv_path)  # Log start of loading step

    resolved_path = csv_path  # Keep local copy of target path
    if not resolved_path.exists() and resolved_path.suffix == "":  # Check if path has no extension and a .csv exists
        candidate = resolved_path.with_suffix(".csv")  # Build candidate path with .csv suffix
        if candidate.exists():  # Switch to candidate if that file exists
            resolved_path = candidate  # Update resolved path to existing .csv file

    try:  # Guard file checks and CSV reading with explicit exceptions
        if not resolved_path.exists():  # Verify target file exists before opening
            raise FileNotFoundError(f"Raw CSV file not found at: {resolved_path}")  # Raise explicit FileNotFoundError
        if not resolved_path.is_file():  # Ensure target is a regular file and not a folder
            raise IsADirectoryError(f"Expected a CSV file, but found a directory: {resolved_path}")  # Raise explicit IsADirectoryError

        with resolved_path.open("r", encoding="utf-8", newline="") as handle:  # Open file safely with UTF-8 encoding
            df = pd.read_csv(handle)  # Parse CSV rows and columns into a DataFrame

    except (FileNotFoundError, IsADirectoryError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:  # Catch expected I/O and parsing errors explicitly
        logger.error("Failed to load raw CSV from '%s': %s", resolved_path, exc, exc_info=True)  # Log error with traceback details before failing
        raise  # Re-raise so caller/top-level runner handles graceful exit

    logger.info("Successfully loaded raw CSV: %d rows and %d columns", len(df), len(df.columns))  # Log INFO with exact row and column counts
    return df  # Return loaded raw DataFrame


def run_step_safely(step_func, *args, **kwargs):  # Execute a pipeline step and handle errors gracefully with traceback
    try:  # Run step function with explicit error capture
        return step_func(*args, **kwargs)  # Return step output if successful
    except Exception as exc:  # Catch unexpected or propagated step exceptions at the boundary
        logger.error("Pipeline step '%s' failed with error: %s", getattr(step_func, "__name__", str(step_func)), exc, exc_info=True)  # Log ERROR with exc_info=True traceback
        if "ipykernel" in sys.modules:  # Detect whether running inside Jupyter/IPython notebook
            logger.warning("Exiting step gracefully in notebook without unhandled crash (reason: %s)", exc)  # Warn that execution stopped gracefully in notebook
            return None  # Return None cleanly in notebook so user can inspect logs
        sys.exit(1)  # Exit cleanly with non-zero status code in standalone script mode


# Configure module logger and load raw data in Cell 1
setup_logger(log_file=Path("logs/pipeline.log"), level=logging.INFO)  # Initialize logger on __name__
raw_df = run_step_safely(load_raw_csv, CSV_PATH)  # Load raw CSV with graceful error handling


# In[2]:


raw_df.head()


# In[3]:


import numpy as np  # Import NumPy for numeric operations, missing markers, and quantile math


def count_iqr_outliers(series: pd.Series) -> int:  # Define a helper function to count outliers outside 1.5 * IQR
    numeric = pd.to_numeric(series, errors="coerce").dropna()  # Convert values to numbers (invalid -> NaN) and drop nulls
    if numeric.empty:  # Check if there are no valid numbers left to test
        return 0  # Return 0 when there is no numeric data

    q1 = numeric.quantile(0.25)  # Compute the 25th percentile (first quartile)
    q3 = numeric.quantile(0.75)  # Compute the 75th percentile (third quartile)
    iqr = q3 - q1  # Compute the Interquartile Range (spread of the middle 50%)
    if iqr == 0:  # Check if Q1 and Q3 are equal (zero spread)
        return 0  # Avoid flagging outliers when spread is zero

    lower = q1 - 1.5 * iqr  # Calculate the lower outlier cutoff fence
    upper = q3 + 1.5 * iqr  # Calculate the upper outlier cutoff fence
    return int(((numeric < lower) | (numeric > upper)).sum())  # Count values below lower or above upper and return as int


def clean_and_prepare_data(df: pd.DataFrame) -> pd.DataFrame:  # Define Step 2 function to clean and inspect the dataset
    logger.info("Starting Step 2: data cleaning and preparation on %d rows", len(df))  # Log the start of Step 2 and row count

    try:  # Start explicit exception handling block (no bare except)
        if df.empty:  # Verify the input DataFrame is not empty
            raise ValueError("Input DataFrame is empty; nothing to clean")  # Raise ValueError if there are no rows

        cleaned = df.copy()  # Copy the DataFrame so the original raw_df stays untouched
        cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]  # Standardize column names to snake_case

        # 1. Identify nulls and blank/whitespace text values
        null_counts = cleaned.isna().sum()  # Count NaN / None / NaT nulls in each column
        for col, cnt in null_counts.items():  # Iterate over each column and its null count
            if cnt > 0:  # Check if the column has at least one null
                log_fn = logger.info if col == "holiday" else logger.warning  # Use INFO for 'holiday' (expected blank on normal days) and WARNING for others
                log_fn("Null/NaN count in '%s': %d", col, int(cnt))  # Log the null count for this column

        text_cols = cleaned.select_dtypes(include=["object", "string"]).columns  # Find all object/string columns
        for col in text_cols:  # Loop through each text column
            stripped = cleaned[col].astype("string").str.strip()  # Convert to string dtype and trim leading/trailing spaces
            blank_cnt = int((stripped.notna() & (stripped == "")).sum())  # Count non-null entries that become empty strings after stripping
            if blank_cnt > 0:  # Check if any blank strings were found
                logger.warning("Blank/whitespace-only entries in '%s': %d", col, blank_cnt)  # Log a warning with the blank count
            cleaned[col] = stripped.replace("", pd.NA)  # Replace empty strings with pd.NA so missing values are uniform

        # 2. Parse timestamps
        if "date_time" in cleaned.columns:  # Check if 'date_time' column exists in the DataFrame
            parsed_dt = pd.to_datetime(cleaned["date_time"], errors="coerce")  # Parse strings into datetime64; invalid strings become NaT
            bad_dt = int(parsed_dt.isna().sum() - cleaned["date_time"].isna().sum())  # Count newly created NaT values from bad timestamps
            if bad_dt > 0:  # Check if any timestamps failed to parse
                logger.warning("Unparseable timestamps in 'date_time': %d", bad_dt)  # Log a warning for unparseable timestamps
            cleaned["date_time"] = parsed_dt  # Save the parsed datetime column back into cleaned

        # 3. Identify impossible physical/domain values (0 K temp, > 9000 mm rain, negative values, > 100% clouds)
        if "temp" in cleaned.columns:  # Check if temperature column ('temp' in Kelvin) is present
            temp_num = pd.to_numeric(cleaned["temp"], errors="coerce")  # Ensure 'temp' is numeric
            bad_temp_mask = temp_num.notna() & (temp_num <= 0)  # Flag temperatures <= 0 Kelvin (physically impossible)
            bad_temp_cnt = int(bad_temp_mask.sum())  # Count how many rows have impossible temperatures
            if bad_temp_cnt > 0:  # Check if any impossible temperatures occurred
                logger.warning("Impossible 'temp' (<= 0 K) found: %d rows -> set to NaN", bad_temp_cnt)  # Log a warning with count
                cleaned.loc[bad_temp_mask, "temp"] = np.nan  # Set impossible temperature cells to NaN

        if "rain_1h" in cleaned.columns:  # Check if 1-hour rainfall column ('rain_1h' in mm) is present
            rain_num = pd.to_numeric(cleaned["rain_1h"], errors="coerce")  # Ensure 'rain_1h' is numeric
            bad_rain_mask = rain_num.notna() & ((rain_num < 0) | (rain_num > 9000))  # Flag negative rain or sensor error > 9000 mm
            bad_rain_cnt = int(bad_rain_mask.sum())  # Count how many rows have impossible rainfall
            if bad_rain_cnt > 0:  # Check if any impossible rainfall values occurred
                logger.warning("Impossible 'rain_1h' (< 0 or > 9000 mm) found: %d rows -> set to NaN", bad_rain_cnt)  # Log a warning with count
                cleaned.loc[bad_rain_mask, "rain_1h"] = np.nan  # Set impossible rainfall cells to NaN

        if "snow_1h" in cleaned.columns:  # Check if 1-hour snowfall column ('snow_1h') is present
            snow_num = pd.to_numeric(cleaned["snow_1h"], errors="coerce")  # Ensure 'snow_1h' is numeric
            bad_snow_mask = snow_num.notna() & (snow_num < 0)  # Flag negative snowfall values as impossible
            bad_snow_cnt = int(bad_snow_mask.sum())  # Count how many rows have negative snowfall
            if bad_snow_cnt > 0:  # Check if any negative snowfall values occurred
                logger.warning("Impossible 'snow_1h' (< 0) found: %d rows -> set to NaN", bad_snow_cnt)  # Log a warning with count
                cleaned.loc[bad_snow_mask, "snow_1h"] = np.nan  # Set impossible snowfall cells to NaN

        if "clouds_all" in cleaned.columns:  # Check if cloud cover percentage column ('clouds_all') is present
            clouds_num = pd.to_numeric(cleaned["clouds_all"], errors="coerce")  # Ensure 'clouds_all' is numeric
            bad_clouds_mask = clouds_num.notna() & ((clouds_num < 0) | (clouds_num > 100))  # Flag cloud % below 0 or above 100
            bad_clouds_cnt = int(bad_clouds_mask.sum())  # Count how many rows have out-of-range cloud %
            if bad_clouds_cnt > 0:  # Check if any out-of-range cloud % values occurred
                logger.warning("Impossible 'clouds_all' (< 0 or > 100) found: %d rows -> set to NaN", bad_clouds_cnt)  # Log a warning with count
                cleaned.loc[bad_clouds_mask, "clouds_all"] = np.nan  # Set impossible cloud cover cells to NaN

        if "traffic_volume" in cleaned.columns:  # Check if 'traffic_volume' column is present
            vol_num = pd.to_numeric(cleaned["traffic_volume"], errors="coerce")  # Ensure 'traffic_volume' is numeric
            bad_vol_mask = vol_num.notna() & (vol_num < 0)  # Flag negative traffic volume as impossible
            bad_vol_cnt = int(bad_vol_mask.sum())  # Count how many rows have negative traffic volume
            if bad_vol_cnt > 0:  # Check if any negative traffic volume rows occurred
                logger.warning("Impossible 'traffic_volume' (< 0) found: %d rows -> set to NaN", bad_vol_cnt)  # Log a warning with count
                cleaned.loc[bad_vol_mask, "traffic_volume"] = np.nan  # Set impossible traffic volume cells to NaN

        # 4. Statistical outliers (IQR) on numeric columns (logged for inspection)
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns  # Select all numeric columns in cleaned
        for col in numeric_cols:  # Loop over each numeric column
            iqr_cnt = count_iqr_outliers(cleaned[col])  # Count IQR outliers in the current column
            if iqr_cnt > 0:  # Check if at least one outlier was found
                logger.info("IQR outliers in '%s': %d rows (flagged for review)", col, iqr_cnt)  # Log outlier count at INFO level

        # 5. Standardize categorical missingness & sort by time
        if "holiday" in cleaned.columns:  # Check if 'holiday' column exists
            cleaned["holiday"] = cleaned["holiday"].fillna("None")  # Fill missing holiday labels with 'None'
        if "weather_main" in cleaned.columns:  # Check if 'weather_main' column exists
            cleaned["weather_main"] = cleaned["weather_main"].fillna("Unknown")  # Fill missing main weather category with 'Unknown'
        if "weather_description" in cleaned.columns:  # Check if 'weather_description' column exists
            cleaned["weather_description"] = cleaned["weather_description"].fillna("unknown")  # Fill missing weather description with 'unknown'

        if "date_time" in cleaned.columns:  # Check if 'date_time' column exists
            cleaned = cleaned.sort_values("date_time").reset_index(drop=True)  # Sort rows chronologically and reset row index

        logger.info("Finished Step 2 data preparation. Shape: %s", cleaned.shape)  # Log completion and resulting DataFrame shape
        return cleaned  # Return the cleaned DataFrame

    except (ValueError, KeyError, TypeError) as exc:  # Catch expected data/key/type errors explicitly
        logger.error("Error during data cleaning and preparation: %s", exc)  # Log the error details
        raise  # Re-raise the exception so callers know Step 2 failed


cleaned_df = clean_and_prepare_data(raw_df)  # Run Step 2 on raw_df and store result in cleaned_df


# In[5]:


import numpy as np  # Import NumPy for numeric arrays and quantile/median calculations


def impute_monthly_iqr_outliers(df: pd.DataFrame, col: str, month_series: pd.Series, factor: float = 1.5) -> tuple[pd.Series, int]:  # Replace outliers per calendar month using that month's median
    numeric = pd.to_numeric(df[col], errors="coerce")  # Convert target column to numeric, turning invalid entries into NaN
    result = numeric.copy()  # Copy series so original column is not modified in place
    global_valid = numeric.dropna()  # Collect valid non-null values across all months as a fallback
    if global_valid.empty:  # Check if column has any valid numeric data at all
        return result, 0  # Return unchanged series and 0 replacements if completely empty

    global_median = float(global_valid.median())  # Compute global median fallback in case a month has no valid values
    total_replaced = 0  # Track total outlier cells replaced across all months

    for m in sorted(month_series.dropna().unique()):  # Iterate through each present calendar month (1..12)
        m_mask = month_series == m  # Boolean mask for rows belonging to month m
        m_vals = numeric.loc[m_mask].dropna()  # Valid numeric values within month m
        if m_vals.empty:  # Skip month if no valid values exist in this month
            continue  # Move to next month

        q1 = m_vals.quantile(0.25)  # Calculate Q1 for this specific month
        q3 = m_vals.quantile(0.75)  # Calculate Q3 for this specific month
        iqr = q3 - q1  # Calculate IQR for this specific month
        if iqr == 0:  # Avoid flagging outliers when monthly IQR is zero
            continue  # Move to next month

        lower = q1 - factor * iqr  # Lower outlier fence for month m
        upper = q3 + factor * iqr  # Upper outlier fence for month m
        outlier_mask = m_mask & numeric.notna() & ((numeric < lower) | (numeric > upper))  # Rows in month m outside monthly IQR bounds
        cnt = int(outlier_mask.sum())  # Count outliers in month m

        if cnt > 0:  # Replace outliers in month m using month m's median
            month_median = float(m_vals.median())  # Monthly median of valid values in month m
            fill_val = month_median if pd.notna(month_median) else global_median  # Use monthly median with global fallback
            result.loc[outlier_mask] = fill_val  # Impute outliers for month m with its monthly median
            total_replaced += cnt  # Accumulate replaced row count

    return result, total_replaced  # Return updated column and total replaced outlier count


def impute_monthly_nan(df: pd.DataFrame, col: str, month_series: pd.Series) -> tuple[pd.Series, int]:  # Fill remaining NaNs per calendar month using that month's median
    numeric = pd.to_numeric(df[col], errors="coerce")  # Ensure column is numeric
    result = numeric.copy()  # Copy series before filling NaNs
    nan_mask = result.isna()  # Identify all NaN positions in this column
    total_fixed = int(nan_mask.sum())  # Count total NaNs to fix
    if total_fixed == 0:  # Nothing to do if there are no NaNs
        return result, 0  # Return series and 0 count

    global_valid = result.dropna()  # Valid values across full dataset for fallback
    global_median = float(global_valid.median()) if not global_valid.empty else 0.0  # Global median fallback (or 0.0 if all NaN)

    for m in sorted(month_series.dropna().unique()):  # Loop through each calendar month (1..12)
        m_nan_mask = nan_mask & (month_series == m)  # Missing values in this column for month m
        if not m_nan_mask.any():  # Skip month if it has no NaNs in this column
            continue  # Move to next month

        m_valid = result.loc[month_series == m].dropna()  # Non-null values in this column for month m
        month_fill = float(m_valid.median()) if not m_valid.empty else global_median  # Monthly median if available, else global median
        result.loc[m_nan_mask] = month_fill  # Fill NaNs in month m with month m's median

    still_nan = result.isna()  # Catch any NaNs where month_series itself was missing
    if still_nan.any():  # Fill leftover NaNs using global median fallback
        result.loc[still_nan] = global_median  # Apply global fallback

    return result, total_fixed  # Return imputed series and count of fixed NaNs


def impute_outliers_and_nan_by_month(df: pd.DataFrame, target_cols: list[str] | None = None) -> pd.DataFrame:  # Apply monthly outlier imputation and monthly NaN imputation
    logger.info("Starting monthly outlier and NaN imputation on %d rows", len(df))  # Log start of monthly imputation step

    try:  # Guard execution with explicit exception handling
        if df.empty:  # Reject empty DataFrames
            raise ValueError("Cannot run monthly imputation on an empty DataFrame")  # Raise ValueError if empty
        if "date_time" not in df.columns:  # Require date_time to determine calendar month
            raise KeyError("Missing required 'date_time' column for monthly imputation")  # Raise KeyError if date_time is absent

        out = df.copy()  # Work on a copy so earlier DataFrames remain untouched
        dt_series = pd.to_datetime(out["date_time"], errors="coerce")  # Ensure date_time is parsed as datetime
        if dt_series.isna().any():  # Warn if any timestamps are invalid before extracting month
            bad_dt_cnt = int(dt_series.isna().sum())  # Count invalid timestamps
            logger.warning("Found %d invalid 'date_time' rows during monthly grouping; month may be NaN", bad_dt_cnt)  # Log warning with count and reason

        out["date_time"] = dt_series  # Store parsed datetime back in DataFrame
        month_series = dt_series.dt.month  # Extract month number (1 to 12) for monthly grouping

        cols_to_process = target_cols if target_cols is not None else [  # Default to key numeric weather/traffic columns
            c for c in ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"] if c in out.columns
        ]  # Keep only columns that actually exist

        for col in cols_to_process:  # Process each numeric column by month
            updated_outliers, replaced_cnt = impute_monthly_iqr_outliers(out, col, month_series, factor=1.5)  # Impute IQR outliers per month
            out[col] = updated_outliers  # Save monthly-outlier-imputed column
            if replaced_cnt > 0:  # Log WARNING when rows/values are modified by outlier imputation
                logger.warning(  # Use WARNING level for data modification
                    "Imputed %d IQR outliers in '%s' using monthly median (reason: values outside monthly 1.5*IQR bounds)",  # Include count and reason
                    replaced_cnt,  # Affected row count
                    col,  # Column name
                )  # End warning log

            updated_nan, fixed_cnt = impute_monthly_nan(out, col, month_series)  # Impute remaining NaNs per month
            out[col] = updated_nan  # Save monthly-NaN-imputed column
            if fixed_cnt > 0:  # Log WARNING when rows/values are imputed for NaNs
                logger.warning(  # Use WARNING level for NaN imputation
                    "Imputed %d NaN values in '%s' using monthly median (reason: missing or invalid sensor values converted to NaN)",  # Include count and reason
                    fixed_cnt,  # Affected row count
                    col,  # Column name
                )  # End warning log

        if "holiday" in out.columns:  # Fill missing holiday labels consistently
            hol_nan = int(out["holiday"].isna().sum())  # Count missing holiday entries
            if hol_nan > 0:  # Log WARNING if holiday NaNs were imputed
                out["holiday"] = out["holiday"].fillna("None")  # Impute missing holiday with 'None'
                logger.warning("Imputed %d missing values in 'holiday' with 'None' (reason: non-holiday hour)", hol_nan)  # Log count and reason

        if "weather_main" in out.columns:  # Fill missing weather_main entries consistently
            wm_nan = int(out["weather_main"].isna().sum())  # Count missing weather_main entries
            if wm_nan > 0:  # Log WARNING if weather_main NaNs were imputed
                out["weather_main"] = out["weather_main"].fillna("Unknown")  # Impute missing weather_main with 'Unknown'
                logger.warning("Imputed %d missing values in 'weather_main' with 'Unknown' (reason: missing weather category)", wm_nan)  # Log count and reason

        if "weather_description" in out.columns:  # Fill missing weather_description entries consistently
            wd_nan = int(out["weather_description"].isna().sum())  # Count missing weather_description entries
            if wd_nan > 0:  # Log WARNING if weather_description NaNs were imputed
                out["weather_description"] = out["weather_description"].fillna("unknown")  # Impute missing weather_description with 'unknown'
                logger.warning("Imputed %d missing values in 'weather_description' with 'unknown' (reason: missing weather description)", wd_nan)  # Log count and reason

        logger.info("Completed monthly imputation. Resulting shape: %s", out.shape)  # Log completion at INFO level
        return out  # Return DataFrame imputed by month

    except Exception as exc:  # Catch errors at step boundary for graceful handling
        logger.error("Monthly imputation failed: %s", exc, exc_info=True)  # Log ERROR with full traceback details
        raise  # Re-raise so caller/runner handles graceful exit


prepared_df = run_step_safely(impute_outliers_and_nan_by_month, cleaned_df)  # Run monthly imputation safely


# In[6]:


def standardize_validate_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:  # Define function to standardize categories, validate date_time, and remove duplicates
    logger.info("Starting next step: standardizing categories, validating date_time, and deduplicating %d rows", len(df))  # Log start of step and input row count

    try:  # Start explicit exception handling block (no bare except)
        if df.empty:  # Verify the input DataFrame is not empty
            raise ValueError("Cannot process an empty DataFrame")  # Raise ValueError if there are no rows

        out = df.copy()  # Work on a copy so prepared_df remains unchanged

        # 1. Standardize inconsistent categorical values (casing, whitespace, and variant labels)
        if "holiday" in out.columns:  # Check if 'holiday' column exists
            holiday_clean = out["holiday"].astype("string").str.strip()  # Convert to string and trim leading/trailing spaces
            holiday_clean = holiday_clean.replace({"": "None", "nan": "None", "NaN": "None", "none": "None", "NONE": "None"})  # Unify casing and 'None' variants
            holiday_clean = holiday_clean.fillna("None")  # Ensure any missing values become 'None'
            # Title-case multi-word holiday names cleanly (e.g., "new years day" -> "New Years Day") while keeping "None" exact
            holiday_clean = holiday_clean.where(holiday_clean == "None", holiday_clean.str.replace(r"\s+", " ", regex=True).str.title())  # Normalize internal spaces and title-case holiday names
            out["holiday"] = holiday_clean  # Save standardized 'holiday' column back to DataFrame
            logger.info("Standardized 'holiday' values. Unique count: %d", int(out["holiday"].nunique()))  # Log unique holiday count after standardization

        if "weather_main" in out.columns:  # Check if 'weather_main' column exists
            wmain_clean = out["weather_main"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)  # Trim whitespace and collapse repeated spaces
            wmain_clean = wmain_clean.replace({"": "Unknown", "nan": "Unknown", "NaN": "Unknown", "unknown": "Unknown", "UNKNOWN": "Unknown"})  # Unify unknown/blank variants
            wmain_clean = wmain_clean.fillna("Unknown")  # Fill any missing values with 'Unknown'
            wmain_clean = wmain_clean.where(wmain_clean == "Unknown", wmain_clean.str.title())  # Standardize casing to Title Case (e.g., "clouds" -> "Clouds")
            out["weather_main"] = wmain_clean  # Save standardized 'weather_main' column back to DataFrame
            logger.info("Standardized 'weather_main' values. Unique count: %d", int(out["weather_main"].nunique()))  # Log unique weather_main count

        if "weather_description" in out.columns:  # Check if 'weather_description' column exists
            wdesc_clean = out["weather_description"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower()  # Trim spaces, collapse spaces, and lowercase descriptions
            wdesc_clean = wdesc_clean.replace({"": "unknown", "nan": "unknown", "none": "unknown"})  # Unify empty/missing/none variants to 'unknown'
            wdesc_clean = wdesc_clean.fillna("unknown")  # Fill any missing values with 'unknown'
            out["weather_description"] = wdesc_clean  # Save standardized 'weather_description' column back to DataFrame
            logger.info("Standardized 'weather_description' values. Unique count: %d", int(out["weather_description"].nunique()))  # Log unique weather_description count

        # 2. Validate date/time field ('date_time')
        if "date_time" in out.columns:  # Check if 'date_time' column exists
            parsed_dt = pd.to_datetime(out["date_time"], errors="coerce")  # Parse timestamps into datetime64, turning invalid entries into NaT
            invalid_dt_mask = parsed_dt.isna()  # Flag rows where date_time is missing or unparseable
            invalid_dt_cnt = int(invalid_dt_mask.sum())  # Count invalid or missing timestamps
            if invalid_dt_cnt > 0:  # Warn if any invalid timestamps are found
                logger.warning("Found %d invalid/missing 'date_time' values; dropping those rows for time validity", invalid_dt_cnt)  # Log invalid timestamp count
                out = out.loc[~invalid_dt_mask].copy()  # Keep only rows with valid timestamps
                parsed_dt = parsed_dt.loc[~invalid_dt_mask]  # Align parsed timestamps with kept rows

            out["date_time"] = parsed_dt  # Assign validated datetime series back to 'date_time'
            out = out.sort_values("date_time").reset_index(drop=True)  # Sort chronologically and reset row index
            logger.info("Validated 'date_time' range: %s to %s", out["date_time"].min(), out["date_time"].max())  # Log earliest and latest valid timestamps
        else:  # Handle case where 'date_time' column is missing
            logger.warning("'date_time' column not found during date/time validation")  # Log warning if column is absent

        # 3. Identify and remove duplicate rows
        before_dedup_cnt = len(out)  # Record row count before deduplication
        exact_dup_mask = out.duplicated(keep="first")  # Identify exact duplicate rows across all columns, keeping the first occurrence
        exact_dup_cnt = int(exact_dup_mask.sum())  # Count exact duplicate rows found
        if exact_dup_cnt > 0:  # Log and remove exact duplicates if any exist
            logger.warning("Identified %d exact duplicate rows; removing duplicates (keeping first occurrence)", exact_dup_cnt)  # Log exact duplicate count
            out = out.loc[~exact_dup_mask].reset_index(drop=True)  # Drop exact duplicates and reset index
        else:  # Log when no exact duplicates are present
            logger.info("No exact duplicate rows found")  # Confirm zero exact duplicates

        if "date_time" in out.columns:  # Also check for duplicate timestamps in 'date_time' (informative check without dropping extra columns blindly)
            ts_dup_cnt = int(out.duplicated(subset=["date_time"], keep="first").sum())  # Count rows sharing an already-seen 'date_time' timestamp
            if ts_dup_cnt > 0:  # Log duplicate timestamp count for awareness
                logger.info("Note: %d rows have repeated 'date_time' timestamps (e.g., multiple weather labels in the same hour)", ts_dup_cnt)  # Explain why hourly data can repeat timestamps

        logger.info("Completed step. Rows: %d -> %d | Final shape: %s", before_dedup_cnt, len(out), out.shape)  # Log row change and final shape
        return out  # Return cleaned, validated, and deduplicated DataFrame

    except (ValueError, KeyError, TypeError) as exc:  # Catch expected data/key/type errors explicitly
        logger.error("Error during standardization, date_time validation, or deduplication: %s", exc)  # Log error details before re-raising
        raise  # Re-raise exception to caller


final_clean_df = standardize_validate_and_deduplicate(prepared_df)  # Run function on prepared_df and store result in final_clean_df


# In[11]:


get_ipython().system('printf ".ipynb_checkpoints/\\n__pycache__/\\n" > .gitignore  # Ignore Jupyter checkpoint clutter')
get_ipython().system('git add .gitignore M33_SmartTraffic.ipynb  # Stage .gitignore and your notebook cleanly')
get_ipython().system('git commit -m "Checkpoint before feature engineering: cleaning and monthly imputation complete"  # Commit the snapshot')
get_ipython().system('git log --oneline  # Confirm the commit is saved in Git history')


# In[12]:


from pathlib import Path  # Import Path to write .gitignore cleanly in Python

Path(".gitignore").write_text(".ipynb_checkpoints/\n__pycache__/\n", encoding="utf-8")  # Create .gitignore without shell commands


# In[13]:


get_ipython().system('git add .gitignore M33_SmartTraffic.ipynb')
get_ipython().system('git commit -m "Checkpoint before feature engineering: cleaning and monthly imputation complete"')
get_ipython().system('git log --oneline')


# In[14]:


from pathlib import Path  # Import Path for clean OS-independent file path handling


def export_cleaned_csv(df: pd.DataFrame, output_dir: Path = Path("data"), file_stem: str = "Traffic_Volume_Cleaned") -> Path:  # Export cleaned DataFrame to local CSV safely
    logger.info("Starting CSV export of %d rows and %d columns", len(df), len(df.columns))  # Log start of export with DataFrame dimensions

    try:  # Guard file creation and CSV writing with explicit error handling
        if df.empty:  # Prevent writing an empty dataset
            raise ValueError("Cannot export an empty DataFrame to CSV")  # Raise explicit ValueError if DataFrame has no rows

        output_dir.mkdir(parents=True, exist_ok=True)  # Create output directory if it does not exist yet
        output_path = output_dir / f"{file_stem}.csv"  # Build full local CSV file path (Traffic_Volume_Cleaned.csv)

        df.to_csv(output_path, index=False, encoding="utf-8")  # Write cleaned DataFrame to CSV without pandas row index column

    except Exception as exc:  # Catch I/O, permission, or serialization errors
        logger.error("Failed to export cleaned CSV '%s': %s", file_stem, exc, exc_info=True)  # Log ERROR with full traceback details
        raise  # Re-raise so run_step_safely handles graceful exit

    logger.info("Successfully exported cleaned CSV to '%s' (%d rows, %d columns)", output_path.resolve(), len(df), len(df.columns))  # Log full path and shape at INFO level
    return output_path  # Return path to saved CSV file


exported_csv_path = run_step_safely(export_cleaned_csv, final_clean_df, Path("data"), "Traffic_Volume_Cleaned")  # Save Traffic_Volume_Cleaned.csv inside ./data/


# In[15]:


import numpy as np  # Import NumPy for pi, sine, and cosine cyclical math
import pandas as pd  # Import pandas for datetime accessors and DataFrame operations


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:  # Create ML-ready time and cyclical features from date_time
    logger.info("Starting time feature engineering on %d rows and %d columns", len(df), len(df.columns))  # Log step start with input dimensions

    try:  # Guard datetime parsing and feature creation explicitly
        if "date_time" not in df.columns:  # Verify date_time exists before extracting calendar features
            raise KeyError("Missing required column 'date_time'")  # Raise KeyError if date_time is absent

        out = df.copy()  # Work on a copy so final_clean_df remains unchanged
        dt = pd.to_datetime(out["date_time"], errors="raise")  # Ensure date_time is a proper pandas datetime Series
        out["date_time"] = dt  # Store normalized datetime values back into date_time

        out["hour"] = dt.dt.hour.astype("int16")  # Extract hour of day (0 to 23)
        out["day_of_week"] = dt.dt.dayofweek.astype("int8")  # Extract day of week (0=Monday through 6=Sunday)
        out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype("int8")  # Flag Saturday (5) and Sunday (6) as 1, else 0

        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0).astype("float32")  # Sine component for 24-hour cycle
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0).astype("float32")  # Cosine component for 24-hour cycle

        out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")  # Sine component for 7-day weekly cycle
        out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")  # Cosine component for 7-day weekly cycle

    except Exception as exc:  # Catch missing columns, parse errors, or type issues
        logger.error("Failed during time feature engineering: %s", exc, exc_info=True)  # Log ERROR with traceback
        raise  # Re-raise exception to run_step_safely

    logger.info("Completed time feature engineering. Output shape: %s", out.shape)  # Log completion and new column count
    return out  # Return DataFrame with new time and cyclical features


ml_time_df = run_step_safely(build_time_features, final_clean_df)  # Execute step safely and store result
ml_time_df[["date_time", "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]].head()  # Preview engineered features


# In[16]:


import pandas as pd  # Import pandas for string matching, indicator creation, and DataFrame manipulation


def build_weather_features(df: pd.DataFrame) -> pd.DataFrame:  # Create ML-ready encoded and derived weather features
    logger.info(  # Log dataset shape before adding weather features at INFO level
        "Before weather feature engineering: %d rows and %d columns",
        len(df),
        len(df.columns),
    )

    try:  # Guard weather column checks and feature creation explicitly
        required_cols = ["weather_main", "weather_description", "temp", "rain_1h", "snow_1h"]  # Required weather columns in cleaned dataset
        missing_cols = [col for col in required_cols if col not in df.columns]  # Identify any missing weather columns
        if missing_cols:  # Abort if expected weather columns are missing
            raise KeyError(f"Missing required weather columns: {missing_cols}")  # Raise KeyError with missing column names

        out = df.copy()  # Copy input DataFrame to preserve upstream datasets unchanged

        weather_main_clean = out["weather_main"].astype(str).str.strip().str.lower()  # Normalize weather_main for reliable matching
        weather_desc_clean = out["weather_description"].astype(str).str.strip().str.lower()  # Normalize weather_description for reliable matching

        severe_main_categories = {"thunderstorm", "drizzle", "rain", "snow", "mist", "fog", "haze", "smoke", "squall", "tornado"}  # Adverse weather_main labels
        severe_desc_keywords = ["thunderstorm", "heavy", "snow", "sleet", "freezing", "fog", "squall", "tornado"]  # Adverse weather_description keywords
        freezing_temp_threshold = 0.0  # Freezing point threshold in Celsius (adjust if temp is in Kelvin)

        logger.debug(  # Log intermediate weather rules and thresholds only when DEBUG mode is enabled
            "Intermediate weather rules -> severe_main_categories=%s, severe_desc_keywords=%s, freezing_temp_threshold=%.2f",
            sorted(severe_main_categories),
            severe_desc_keywords,
            freezing_temp_threshold,
        )

        # Derived weather indicators (binary flags + combined precipitation)
        out["has_rain"] = (out["rain_1h"] > 0).astype("int8")  # Flag hours with measurable rainfall
        out["has_snow"] = (out["snow_1h"] > 0).astype("int8")  # Flag hours with measurable snowfall
        out["has_precipitation"] = ((out["rain_1h"] > 0) | (out["snow_1h"] > 0)).astype("int8")  # Flag any rain or snow in the hour
        out["is_freezing"] = (out["temp"] <= freezing_temp_threshold).astype("int8")  # Flag temperatures at or below threshold

        desc_severe_mask = pd.Series(False, index=out.index)  # Initialize boolean mask for severe description keywords
        for kw in severe_desc_keywords:  # Check each keyword against weather_description
            desc_severe_mask = desc_severe_mask | weather_desc_clean.str.contains(kw, na=False)  # Accumulate matches across keywords

        out["is_adverse_weather"] = (  # Flag adverse weather from main category, description keywords, or precipitation
            weather_main_clean.isin(severe_main_categories)
            | desc_severe_mask
            | (out["has_precipitation"] == 1)
        ).astype("int8")

        # Encode categorical weather_main via one-hot / dummy variables
        weather_dummies = pd.get_dummies(  # Convert weather_main into numeric binary indicator columns
            weather_main_clean.str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"),  # Sanitize category names for column headers
            prefix="weather",  # Prefix encoded columns clearly as weather_*
            dtype="int8",  # Use compact int8 flags for ML readiness
        )
        out = pd.concat([out, weather_dummies], axis=1)  # Append encoded weather indicator columns to DataFrame

        # Frequency-encode weather_description to capture high-cardinality description rarity without 37 sparse columns
        desc_freq = weather_desc_clean.value_counts(normalize=True)  # Compute relative frequency of each weather_description
        logger.debug(  # Log top 5 most frequent weather_description proportions at DEBUG level
            "Intermediate weather_description top 5 frequencies: %s",
            desc_freq.head(5).round(6).to_dict(),
        )
        out["weather_desc_freq"] = weather_desc_clean.map(desc_freq).fillna(0.0).astype("float32")  # Map description frequency onto each row

    except Exception as exc:  # Catch column errors, type errors, or encoding issues
        logger.error("Failed during weather feature engineering: %s", exc, exc_info=True)  # Log ERROR with full traceback
        raise  # Re-raise exception to run_step_safely

    logger.info(  # Log dataset shape after adding weather features at INFO level
        "After weather feature engineering: %d rows and %d columns",
        len(out),
        len(out.columns),
    )
    return out  # Return DataFrame enriched with weather features


ml_weather_df = run_step_safely(build_weather_features, ml_time_df)  # Run weather feature step safely on ml_time_df


# In[17]:


import pandas as pd  # Import pandas for string matching, indicator creation, and DataFrame manipulation


def build_weather_features(df: pd.DataFrame) -> pd.DataFrame:  # Create ML-ready encoded and derived weather features
    logger.info(  # Log dataset shape before adding weather features at INFO level
        "Before weather feature engineering: %d rows and %d columns",
        len(df),
        len(df.columns),
    )

    try:  # Guard weather column checks and feature creation explicitly
        required_cols = ["weather_main", "weather_description", "temp", "rain_1h", "snow_1h"]  # Required weather columns in cleaned dataset
        missing_cols = [col for col in required_cols if col not in df.columns]  # Identify any missing weather columns
        if missing_cols:  # Abort if expected weather columns are missing
            raise KeyError(f"Missing required weather columns: {missing_cols}")  # Raise KeyError with missing column names

        out = df.copy()  # Copy input DataFrame to preserve upstream datasets unchanged

        kelvin_to_celsius_offset = 273.15  # Offset to convert Kelvin temperatures to Celsius
        freezing_temp_celsius = 0.0  # Freezing threshold in Celsius (0.0 °C)
        severe_main_categories = {"thunderstorm", "drizzle", "rain", "snow", "mist", "fog", "haze", "smoke", "squall", "tornado"}  # Adverse weather_main labels
        severe_desc_keywords = ["thunderstorm", "heavy", "snow", "sleet", "freezing", "fog", "squall", "tornado"]  # Adverse weather_description keywords

        logger.debug(  # Log intermediate weather conversion constants, thresholds, and rules at DEBUG level
            "Intermediate weather rules -> kelvin_offset=%.2f, freezing_c=%.2f, severe_main=%s, severe_desc=%s",
            kelvin_to_celsius_offset,
            freezing_temp_celsius,
            sorted(severe_main_categories),
            severe_desc_keywords,
        )

        # Convert Kelvin temperature to Celsius and derive freezing indicator
        out["temp_c"] = (out["temp"] - kelvin_to_celsius_offset).astype("float32")  # Convert temperature from Kelvin to Celsius
        out["is_freezing"] = (out["temp_c"] <= freezing_temp_celsius).astype("int8")  # Flag temperatures at or below 0 °C

        # Derived precipitation and adverse weather indicators
        out["has_rain"] = (out["rain_1h"] > 0).astype("int8")  # Flag hours with measurable rainfall
        out["has_snow"] = (out["snow_1h"] > 0).astype("int8")  # Flag hours with measurable snowfall
        out["has_precipitation"] = ((out["rain_1h"] > 0) | (out["snow_1h"] > 0)).astype("int8")  # Flag any rain or snow in the hour

        weather_main_clean = out["weather_main"].astype(str).str.strip().str.lower()  # Normalize weather_main for reliable matching
        weather_desc_clean = out["weather_description"].astype(str).str.strip().str.lower()  # Normalize weather_description for reliable matching

        desc_severe_mask = pd.Series(False, index=out.index)  # Initialize boolean mask for severe description keywords
        for kw in severe_desc_keywords:  # Check each keyword against weather_description
            desc_severe_mask = desc_severe_mask | weather_desc_clean.str.contains(kw, na=False)  # Accumulate matches across keywords

        out["is_adverse_weather"] = (  # Flag adverse weather from main category, description keywords, or precipitation
            weather_main_clean.isin(severe_main_categories)
            | desc_severe_mask
            | (out["has_precipitation"] == 1)
        ).astype("int8")

        # One-hot encode weather_main and frequency-encode weather_description
        weather_dummies = pd.get_dummies(  # Convert weather_main into numeric binary indicator columns
            weather_main_clean.str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"),  # Sanitize category names for column headers
            prefix="weather",  # Prefix encoded columns clearly as weather_*
            dtype="int8",  # Use compact int8 flags for ML readiness
        )
        out = pd.concat([out, weather_dummies], axis=1)  # Append encoded weather indicator columns to DataFrame

        desc_freq = weather_desc_clean.value_counts(normalize=True)  # Compute relative frequency of each weather_description
        logger.debug(  # Log top 5 most frequent weather_description proportions at DEBUG level
            "Intermediate weather_description top 5 frequencies: %s",
            desc_freq.head(5).round(6).to_dict(),
        )
        out["weather_desc_freq"] = weather_desc_clean.map(desc_freq).fillna(0.0).astype("float32")  # Map description frequency onto each row

    except Exception as exc:  # Catch column errors, type errors, or encoding issues
        logger.error("Failed during weather feature engineering: %s", exc, exc_info=True)  # Log ERROR with full traceback
        raise  # Re-raise exception to run_step_safely

    logger.info(  # Log dataset shape after adding weather features at INFO level
        "After weather feature engineering: %d rows and %d columns",
        len(out),
        len(out.columns),
    )
    return out  # Return DataFrame enriched with weather features


ml_weather_df = run_step_safely(build_weather_features, ml_time_df)  # Run weather feature step safely on ml_time_df


# In[18]:


import numpy as np  # Import NumPy for log1p transformation and numerical array operations
import pandas as pd  # Import pandas for DataFrame manipulation and Series operations


def _zscore_scale(series: pd.Series) -> tuple[pd.Series, float, float]:  # Compute z-score scaled Series along with mean and std
    s = series.astype("float64")  # Convert input Series to float64 for numerical precision
    mean_val = float(s.mean())  # Calculate arithmetic mean of values
    std_val = float(s.std(ddof=0))  # Calculate population standard deviation (ddof=0)
    if std_val == 0.0 or np.isnan(std_val):  # Guard against zero-variance or all-NaN columns
        scaled = pd.Series(0.0, index=s.index, dtype="float32")  # Return zeros if column has no spread
        return scaled, mean_val, 0.0  # Return zeroed Series and fallback std of 0.0
    scaled = ((s - mean_val) / std_val).astype("float32")  # Apply z-score normalization and cast to float32
    return scaled, mean_val, std_val  # Return scaled Series and exact z-score parameters


def _minmax_scale(series: pd.Series) -> tuple[pd.Series, float, float]:  # Compute min-max [0, 1] scaled Series with min and max
    s = series.astype("float64")  # Convert input Series to float64 for numerical precision
    min_val = float(s.min())  # Calculate minimum value
    max_val = float(s.max())  # Calculate maximum value
    span = max_val - min_val  # Compute total range between max and min
    if span == 0.0 or np.isnan(span):  # Guard against constant or all-NaN columns
        scaled = pd.Series(0.0, index=s.index, dtype="float32")  # Return zeros if min equals max
        return scaled, min_val, max_val  # Return zeroed Series and min/max bounds
    scaled = ((s - min_val) / span).astype("float32")  # Scale values linearly into [0.0, 1.0] as float32
    return scaled, min_val, max_val  # Return scaled Series and min/max bounds


def build_normalization_features(df: pd.DataFrame) -> pd.DataFrame:  # Add model-tailored normalized columns to DataFrame
    logger.info(  # Log dataset shape before normalization at INFO level
        "Before normalization feature engineering: %d rows and %d columns",
        len(df),
        len(df.columns),
    )

    try:  # Guard required columns, scaling math, and DataFrame assembly
        required_cols = ["temp_c", "clouds_all", "traffic_volume", "rain_1h", "snow_1h"]  # Columns needed for normalization plan
        missing_cols = [col for col in required_cols if col not in df.columns]  # Check for any missing required columns
        if missing_cols:  # Raise clear error if required columns are absent
            raise KeyError(f"Missing required normalization columns: {missing_cols}")  # Raise KeyError listing missing columns

        out = df.copy()  # Copy input DataFrame so upstream DataFrames remain unchanged
        debug_params = {}  # Collect intermediate scaling parameters to log only at DEBUG level

        # 1. Z-score standardization for Neural Network, LSTM, Regression / Classification
        out["temp_c_z"], t_mean, t_std = _zscore_scale(out["temp_c"])  # Z-score standardize Celsius temperature
        out["clouds_all_z"], c_mean, c_std = _zscore_scale(out["clouds_all"])  # Z-score standardize cloud cover percentage
        debug_params["temp_c_z"] = {"mean": round(t_mean, 6), "std": round(t_std, 6)}  # Store temp_c z-score stats
        debug_params["clouds_all_z"] = {"mean": round(c_mean, 6), "std": round(c_std, 6)}  # Store clouds_all z-score stats

        # 2. Min-max [0, 1] scaling for K-means clustering
        out["temp_c_01"], t_min, t_max = _minmax_scale(out["temp_c"])  # Min-max scale temp_c into [0, 1]
        out["clouds_all_01"], c_min, c_max = _minmax_scale(out["clouds_all"])  # Min-max scale clouds_all into [0, 1]
        out["traffic_volume_01"], v_min, v_max = _minmax_scale(out["traffic_volume"])  # Min-max scale traffic_volume into [0, 1]
        debug_params["temp_c_01"] = {"min": round(t_min, 6), "max": round(t_max, 6)}  # Store temp_c min-max bounds
        debug_params["clouds_all_01"] = {"min": round(c_min, 6), "max": round(c_max, 6)}  # Store clouds_all min-max bounds
        debug_params["traffic_volume_01"] = {"min": round(v_min, 6), "max": round(v_max, 6)}  # Store traffic_volume min-max bounds

        # 3. log1p + min-max [0, 1] scaling for skewed precipitation columns
        rain_log1p = np.log1p(out["rain_1h"].clip(lower=0.0))  # Apply log(1 + x) to reduce heavy-rain skew safely
        out["rain_1h_log1p_01"], r_min, r_max = _minmax_scale(rain_log1p)  # Scale log1p rain into [0, 1]
        debug_params["rain_1h_log1p_01"] = {"log1p_min": round(r_min, 6), "log1p_max": round(r_max, 6)}  # Store log1p rain bounds

        snow_log1p = np.log1p(out["snow_1h"].clip(lower=0.0))  # Apply log(1 + x) to reduce heavy-snow skew safely
        out["snow_1h_log1p_01"], s_min, s_max = _minmax_scale(snow_log1p)  # Scale log1p snow into [0, 1]
        debug_params["snow_1h_log1p_01"] = {"log1p_min": round(s_min, 6), "log1p_max": round(s_max, 6)}  # Store log1p snow bounds

        logger.debug(  # Log intermediate scaling parameters only when DEBUG mode is active
            "Intermediate normalization parameters: %s",
            debug_params,
        )

    except Exception as exc:  # Catch missing columns, numeric cast errors, or unexpected failures
        logger.error("Failed during normalization feature engineering: %s", exc, exc_info=True)  # Log ERROR with traceback
        raise  # Re-raise exception to run_step_safely

    logger.info(  # Log dataset shape after normalization at INFO level
        "After normalization feature engineering: %d rows and %d columns",
        len(out),
        len(out.columns),
    )
    return out  # Return DataFrame with normalized columns appended


ml_norm_df = run_step_safely(build_normalization_features, ml_weather_df)  # Execute normalization step safely on ml_weather_df


# In[19]:


import matplotlib.pyplot as plt  # Import matplotlib for visualizing congestion distributions and thresholds
import numpy as np  # Import NumPy for percentile/quantile calculations
import pandas as pd  # Import pandas for binning, DataFrame manipulation, and summaries


def build_congestion_categories(df: pd.DataFrame) -> pd.DataFrame:  # Create data-driven 3-tier and 4-tier congestion columns
    logger.info(  # Log dataset shape before creating congestion categories at INFO level
        "Before congestion category creation: %d rows and %d columns",
        len(df),
        len(df.columns),
    )

    try:  # Guard column validation, quantile cutoffs, and bin assignment
        if "traffic_volume" not in df.columns:  # Ensure traffic_volume exists in input DataFrame
            raise KeyError("Missing required column: 'traffic_volume'")  # Raise KeyError if traffic_volume is missing

        out = df.copy()  # Copy input DataFrame so upstream datasets stay untouched
        vol = out["traffic_volume"].astype("float64")  # Convert traffic_volume to float64 for clean quantile computation

        # 1. Data-driven 3-tier (tertile: 33.3rd and 66.7th percentiles)
        q3_low, q3_high = np.nanpercentile(vol, [100 / 3, 200 / 3])  # Compute tertile cutoffs from empirical traffic_volume
        bins_3 = [-np.inf, q3_low, q3_high, np.inf]  # Define bin edges for 3 tiers
        labels_3 = ["Low", "Moderate", "High"]  # Define ordered labels for 3-tier congestion
        out["congestion_3tier"] = pd.cut(  # Assign each row to a 3-tier congestion category
            vol,
            bins=bins_3,
            labels=labels_3,
            include_lowest=True,
        ).astype("category")

        # 2. Data-driven 4-tier (quartile: 25th, 50th, and 75th percentiles)
        q4_25, q4_50, q4_75 = np.nanpercentile(vol, [25, 50, 75])  # Compute quartile cutoffs from empirical traffic_volume
        bins_4 = [-np.inf, q4_25, q4_50, q4_75, np.inf]  # Define bin edges for 4 tiers
        labels_4 = ["Free-Flow", "Moderate", "Heavy", "Severe"]  # Define ordered labels for 4-tier congestion
        out["congestion_4tier"] = pd.cut(  # Assign each row to a 4-tier congestion category
            vol,
            bins=bins_4,
            labels=labels_4,
            include_lowest=True,
        ).astype("category")

        counts_3 = out["congestion_3tier"].value_counts(dropna=False).to_dict()  # Count rows per 3-tier label
        counts_4 = out["congestion_4tier"].value_counts(dropna=False).to_dict()  # Count rows per 4-tier label

        logger.debug(  # Log exact thresholds and bin distributions only when DEBUG mode is enabled
            "Congestion cutoffs & counts -> 3-tier thresholds=[%.2f, %.2f] counts=%s | 4-tier thresholds=[%.2f, %.2f, %.2f] counts=%s",
            q3_low,
            q3_high,
            counts_3,
            q4_25,
            q4_50,
            q4_75,
            counts_4,
        )

    except Exception as exc:  # Log any errors during congestion category generation
        logger.error("Failed during congestion category creation: %s", exc, exc_info=True)  # Log ERROR with traceback
        raise  # Re-raise to run_step_safely

    logger.info(  # Log dataset shape after adding congestion categories at INFO level
        "After congestion category creation: %d rows and %d columns",
        len(out),
        len(out.columns),
    )
    return out  # Return DataFrame containing both congestion_3tier and congestion_4tier


ml_congestion_df = run_step_safely(build_congestion_categories, ml_norm_df)  # Run safely on ml_norm_df


# In[20]:


def plot_congestion_comparison(df: pd.DataFrame) -> None:  # Visualize 3-tier vs. 4-tier congestion splits on traffic_volume
    vol = df["traffic_volume"]  # Extract traffic_volume series
    q3_low, q3_high = np.nanpercentile(vol, [100 / 3, 200 / 3])  # Tertile cutoffs
    q4_25, q4_50, q4_75 = np.nanpercentile(vol, [25, 50, 75])  # Quartile cutoffs

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))  # Create 1x3 side-by-side comparison figure

    # Panel 1: Histogram of traffic_volume with 3-tier and 4-tier cutoffs
    axes[0].hist(vol, bins=40, color="#90CAF9", edgecolor="white", alpha=0.85)  # Plot volume distribution
    axes[0].axvline(q3_low, color="#1565C0", linestyle="--", linewidth=1.5, label=f"3-Tier Low/Mod ({q3_low:.0f})")  # Tertile 1
    axes[0].axvline(q3_high, color="#0D47A1", linestyle="--", linewidth=1.5, label=f"3-Tier Mod/High ({q3_high:.0f})")  # Tertile 2
    axes[0].axvline(q4_50, color="#E65100", linestyle=":", linewidth=1.8, label=f"4-Tier Median ({q4_50:.0f})")  # Quartile 2
    axes[0].axvline(q4_75, color="#B71C1C", linestyle="-.", linewidth=1.5, label=f"4-Tier Q75 ({q4_75:.0f})")  # Quartile 3
    axes[0].set_title("Traffic Volume Distribution & Cutoffs")  # Set panel 1 title
    axes[0].set_xlabel("traffic_volume")  # Set x-axis label
    axes[0].set_ylabel("Row Count")  # Set y-axis label
    axes[0].legend(fontsize=8)  # Display threshold legend

    # Panel 2: 3-tier counts
    c3 = df["congestion_3tier"].value_counts().reindex(["Low", "Moderate", "High"])  # Ordered 3-tier counts
    axes[1].bar(c3.index.astype(str), c3.values, color=["#66BB6A", "#FFA726", "#EF5350"])  # Plot 3-tier bar chart
    for idx, val in enumerate(c3.values):  # Annotate exact row count above each bar
        axes[1].text(idx, val + 300, f"{val:,}", ha="center", va="bottom", fontsize=9)  # Add count label
    axes[1].set_title("3-Tier Congestion (Tertiles)")  # Set panel 2 title
    axes[1].set_ylabel("Row Count")  # Set y-axis label

    # Panel 3: 4-tier counts
    c4 = df["congestion_4tier"].value_counts().reindex(["Free-Flow", "Moderate", "Heavy", "Severe"])  # Ordered 4-tier counts
    axes[2].bar(c4.index.astype(str), c4.values, color=["#4FC3F7", "#81C784", "#FFB74D", "#E57373"])  # Plot 4-tier bar chart
    for idx, val in enumerate(c4.values):  # Annotate exact row count above each bar
        axes[2].text(idx, val + 300, f"{val:,}", ha="center", va="bottom", fontsize=9)  # Add count label
    axes[2].set_title("4-Tier Congestion (Quartiles)")  # Set panel 3 title
    axes[2].set_ylabel("Row Count")  # Set y-axis label

    plt.tight_layout()  # Adjust subplot spacing cleanly
    plt.show()  # Render figure


plot_congestion_comparison(ml_congestion_df)  # Generate side-by-side congestion comparison plots


# In[21]:


from pathlib import Path  # Import Path for clean file output path handling
import pandas as pd  # Import pandas for DataFrame operations


def build_ml_training_ready_dataset(
    df: pd.DataFrame,
    selected_congestion: str = "congestion_4tier",  # Selected congestion target/category column
    drop_kelvin_temp: bool = True,  # Drop raw Kelvin 'temp' so only Celsius columns are kept
    output_parquet_path: str | None = "ml_training_ready.parquet",  # Optional Parquet export path
    output_csv_path: str | None = None,  # Optional CSV export path if preferred
) -> pd.DataFrame:  # Produce final ML training-ready DataFrame and log consolidated AFTER shape
    try:  # Guard column validation, cleanup, export, and logging
        if selected_congestion not in df.columns:  # Ensure chosen congestion column exists
            raise KeyError(f"Selected congestion column '{selected_congestion}' not found in DataFrame")  # Raise KeyError

        out = df.copy()  # Copy DataFrame so ml_congestion_df remains untouched

        # Drop the unselected congestion column so only 4-tier congestion remains
        other_congestion_cols = [
            col for col in ["congestion_3tier", "congestion_4tier"]
            if col in out.columns and col != selected_congestion
        ]
        cols_to_drop = list(other_congestion_cols)  # Start drop list with unselected congestion column

        # Optionally drop raw Kelvin 'temp' to enforce strictly Celsius temperature columns
        if drop_kelvin_temp and "temp" in out.columns:  # Check if raw Kelvin column exists
            cols_to_drop.append("temp")  # Add Kelvin 'temp' to drop list

        if cols_to_drop:  # Remove unwanted columns cleanly if present
            out = out.drop(columns=cols_to_drop)  # Drop selected columns from working copy

        # Ensure selected congestion column is an ordered categorical type
        tier_order = ["Free-Flow", "Moderate", "Heavy", "Severe"]  # Expected 4-tier ordering
        if selected_congestion == "congestion_4tier" and set(out[selected_congestion].dropna().unique()).issubset(set(tier_order)):  # Verify labels match 4-tier set
            out[selected_congestion] = pd.Categorical(  # Enforce ordered category dtype for modeling & rule mining
                out[selected_congestion],
                categories=tier_order,
                ordered=True,
            )

        logger.debug(  # Log final cleanup details and class counts at DEBUG level
            "Finalized ML dataset -> kept=%s, dropped=%s, class_counts=%s",
            selected_congestion,
            cols_to_drop,
            out[selected_congestion].value_counts(dropna=False).to_dict(),
        )

        # Export ML training-ready dataset if path(s) are specified
        if output_parquet_path:  # Save to Parquet when path is provided
            parquet_file = Path(output_parquet_path)  # Convert string path to Path object
            out.to_parquet(parquet_file, index=False)  # Write ML training-ready DataFrame to Parquet
            logger.debug("Saved ML training-ready Parquet file to: %s", parquet_file.resolve())  # Log saved file path at DEBUG

        if output_csv_path:  # Save to CSV if an optional CSV path is also provided
            csv_file = Path(output_csv_path)  # Convert string path to Path object
            out.to_csv(csv_file, index=False)  # Write ML training-ready DataFrame to CSV
            logger.debug("Saved ML training-ready CSV file to: %s", csv_file.resolve())  # Log saved CSV path at DEBUG

        logger.info(  # Single consolidated AFTER log of the final ML training-ready dataset shape
            "AFTER ML feature engineering pipeline: %d rows and %d columns (target/tier=%s)",
            len(out),
            len(out.columns),
            selected_congestion,
        )
        return out  # Return finalized ML training-ready DataFrame

    except Exception as exc:  # Catch and log any errors during finalization
        logger.error("Failed to build ML training-ready dataset: %s", exc, exc_info=True)  # Log ERROR with traceback
        raise  # Re-raise to run_step_safely


# Run on ml_congestion_df (48,187 rows x 43 columns):
# - Drops 'congestion_3tier' (-1 col) and 'temp' (-1 col if drop_kelvin_temp=True) -> 41 columns
ml_ready_df = run_step_safely(
    build_ml_training_ready_dataset,
    ml_congestion_df,
    selected_congestion="congestion_4tier",
    drop_kelvin_temp=True,
    output_parquet_path="ml_training_ready.parquet",
    output_csv_path=None,
)


# In[22]:


from pathlib import Path  # Import Path for cross-platform folder and CSV path handling
import pandas as pd  # Import pandas for DataFrame CSV export


def log_and_export_ml_csv(
    df: pd.DataFrame,
    data_dir: str = "Data",  # Target folder name for exported dataset
    filename: str = "Traffic_Volume_MLTraining_Ready.csv",  # Updated output CSV file name
) -> pd.DataFrame:  # Log dataset details and export CSV to Data folder
    logger.info(  # Log dataset shape before CSV export at INFO level
        "Logging ML training-ready dataset before CSV export: %d rows and %d columns",
        len(df),
        len(df.columns),
    )

    try:  # Guard directory creation, CSV export, and logging
        out_dir = Path(data_dir)  # Resolve target directory path
        out_dir.mkdir(parents=True, exist_ok=True)  # Create Data folder if it does not already exist
        csv_path = out_dir / filename  # Build full path Data/Traffic_Volume_MLTraining_Ready.csv

        df.to_csv(csv_path, index=False)  # Export DataFrame to CSV without row index

        logger.debug(  # Log file location and column names at DEBUG level
            "Exported CSV to '%s' with columns=%s",
            csv_path.resolve(),
            list(df.columns),
        )
        logger.info(  # Confirm successful CSV export at INFO level
            "Successfully exported ML training-ready CSV to '%s' (%d rows, %d columns)",
            csv_path,
            len(df),
            len(df.columns),
        )
        return df  # Return DataFrame unchanged for downstream steps

    except Exception as exc:  # Catch and log any export or path errors
        logger.error("Failed to export ML training-ready CSV: %s", exc, exc_info=True)  # Log ERROR with traceback
        raise  # Re-raise exception to run_step_safely


# Export ml_ready_df (48,187 rows x 41 columns) to Data/Traffic_Volume_MLTraining_Ready.csv
ml_ready_df = run_step_safely(
    log_and_export_ml_csv,
    ml_ready_df,
    data_dir="Data",
    filename="Traffic_Volume_MLTraining_Ready.csv",
)


# In[ ]:




