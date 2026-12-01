import logging  # Import Python's built-in logging module to record status, warnings, and errors
from pathlib import Path  # Import Path for clean, cross-platform file and folder paths
import pandas as pd  # Import pandas for reading and working with tabular CSV data

logger = logging.getLogger(__name__)  # Create a logger named after this module ("__main__" or "pipeline")

# Build the default path to your CSV file inside Instructions&Data under the user's home folder
CSV_PATH = (
    Path.home()  # Get the current user's home directory (e.g., C:\Users\ASUS)
    / "Desktop"  # Move into the Desktop folder
    / "ML-AI"  # Move into the ML-AI folder
    / "Module33_CapstoneProject"  # Move into the Module33_CapstoneProject folder
    / "Instructions&Data"  # Move into the Instructions&Data folder
    / "Metro_Interstate_Traffic_Volume.csv"  # Target the CSV file name
)  # Close the parenthesized path expression


def setup_logging(log_file: Path = Path("logs/pipeline.log"), level: int = logging.INFO) -> None:  # Define a helper to configure console and file logging
    log_file.parent.mkdir(parents=True, exist_ok=True)  # Create the parent folder (e.g., logs/) if it does not exist yet

    formatter = logging.Formatter(  # Create a log message layout formatter
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",  # Include timestamp, severity level, logger name, and message
        datefmt="%Y-%m-%d %H:%M:%S",  # Format timestamps as YYYY-MM-DD HH:MM:SS
    )  # Finish configuring the formatter

    root_logger = logging.getLogger()  # Get the root logger that controls all loggers in the program
    root_logger.setLevel(level)  # Set the minimum log level (e.g., INFO or DEBUG)
    root_logger.handlers.clear()  # Remove any old handlers so duplicate log lines are not printed

    console_handler = logging.StreamHandler()  # Create a handler that writes log messages to the terminal/console
    console_handler.setFormatter(formatter)  # Attach the formatting layout to the console handler

    file_handler = logging.FileHandler(log_file, encoding="utf-8")  # Create a handler that writes log messages to a text log file in UTF-8
    file_handler.setFormatter(formatter)  # Attach the formatting layout to the file handler

    root_logger.addHandler(console_handler)  # Register the console handler with the root logger
    root_logger.addHandler(file_handler)  # Register the file handler with the root logger


def load_raw_csv(csv_path: Path = CSV_PATH) -> pd.DataFrame:  # Define a function that loads the raw CSV and returns a pandas DataFrame
    logger.info("Loading raw CSV from: %s", csv_path)  # Log an informational message showing which CSV path is being loaded

    if not csv_path.exists() and csv_path.suffix == "":  # Check if the path is missing and has no file extension
        candidate = csv_path.with_suffix(".csv")  # Try appending ".csv" to the path
        if candidate.exists():  # Check if that ".csv" version exists on disk
            csv_path = candidate  # Use the resolved ".csv" path

    try:  # Start a guarded block to catch file I/O and CSV parsing errors safely
        if not csv_path.exists():  # Check whether the target file exists
            raise FileNotFoundError(f"CSV file not found at: {csv_path}")  # Raise FileNotFoundError if missing
        if not csv_path.is_file():  # Check whether the path points to a file rather than a folder
            raise IsADirectoryError(f"Expected a file, got directory: {csv_path}")  # Raise IsADirectoryError if it is a folder

        with csv_path.open("r", encoding="utf-8", newline="") as f:  # Open the CSV file safely for reading with UTF-8 encoding
            df = pd.read_csv(f)  # Parse the CSV contents into a pandas DataFrame

    except (FileNotFoundError, IsADirectoryError) as exc:  # Catch missing-file or directory errors specifically
        logger.error("File check failed: %s", exc)  # Log the error details
        raise  # Re-raise the exception so the caller knows loading failed
    except pd.errors.EmptyDataError as exc:  # Catch cases where the CSV file is completely empty
        logger.error("CSV file is empty: %s", csv_path)  # Log that the file has no data/columns
        raise ValueError(f"Empty CSV file: {csv_path}") from exc  # Raise a clear ValueError chained to the original error
    except pd.errors.ParserError as exc:  # Catch malformed CSV syntax/delimiter errors
        logger.error("CSV parsing failed for '%s': %s", csv_path, exc)  # Log the parsing error
        raise ValueError(f"Malformed CSV file: {csv_path}") from exc  # Raise a clear ValueError chained to the original error
    except UnicodeDecodeError as exc:  # Catch character encoding errors while reading the file
        logger.error("Encoding error reading '%s': %s", csv_path, exc)  # Log the encoding error
        raise ValueError(f"UTF-8 decode error in: {csv_path}") from exc  # Raise a clear ValueError chained to the original error
    except OSError as exc:  # Catch other operating system / disk / permission I/O errors
        logger.error("I/O error reading '%s': %s", csv_path, exc)  # Log the OS error
        raise  # Re-raise the OSError so the caller can handle or abort

    logger.info("Loaded CSV successfully: %d rows, %d columns", len(df), len(df.columns))  # Log how many rows and columns were loaded
    logger.debug("Columns: %s", list(df.columns))  # Log all column names when DEBUG logging is enabled
    return df  # Return the loaded DataFrame


def main() -> None:  # Define the main entry-point function for running Step 1
    setup_logging(level=logging.INFO)  # Initialize logging at the INFO level
    try:  # Guard the main pipeline step so errors are logged cleanly
        df = load_raw_csv()  # Load the raw traffic CSV using the default path
        logger.info("Step 1 complete. Shape: %s", df.shape)  # Log completion along with the DataFrame's (rows, columns) shape
    except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:  # Catch expected load/validation errors without using a bare except
        logger.error("Pipeline stopped due to error: %s", exc)  # Log why the pipeline stopped


if __name__ == "__main__":  # Run main() only when this file is executed directly as a script
    main()  # Call main()