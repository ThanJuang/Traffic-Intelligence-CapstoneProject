# ==============================================================================
# BLOCK NAME: p3_rs6_fastapi_app | VERSION: RS6_app_v2
# PURPOSE: FastAPI service for RS6 travel recommendations with /health,
#          POST /predict, and GET /predict using rs6_service_engine.py
# ==============================================================================

from contextlib import asynccontextmanager  # Manage FastAPI startup and shutdown lifecycle hooks
import importlib.util  # Load rs6_service_engine.py by explicit file path
import logging  # Standard Python logging module for internal status reporting
import os  # Read environment variables such as MLFLOW_TRACKING_URI
from pathlib import Path  # Cross-platform filesystem path handling
import sys  # Access sys.modules and stdout stream handler
from typing import Any, Dict, Union  # Type hints for request payloads and JSON responses

from fastapi import FastAPI, HTTPException, Query  # FastAPI web app, error responses, and query params
import mlflow  # Experiment, parameter, and metric tracking library
from pydantic import BaseModel, Field  # Request schema validation with Pydantic

logger = logging.getLogger(__name__)  # Retrieve module-level logger per engineering rules
logger.setLevel(logging.INFO)  # Capture INFO and WARNING log messages
if not logger.handlers:  # Avoid adding duplicate stream handlers on reload
    _api_handler = logging.StreamHandler(sys.stdout)  # Stream log records to stdout
    _api_handler.setFormatter(  # Format timestamp, log level, logger name, and message
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )  # End log formatter configuration
    logger.addHandler(_api_handler)  # Attach stdout handler to logger

APP_VERSION_RS6: str = "RS6_app_v2"  # Explicit version tag for this FastAPI module
MLFLOW_EXP_RS6_API: str = "P3T5_RecommendationSystem_RS6_FastAPI"  # Dedicated MLflow experiment name

CURRENT_FILE: Path = Path(__file__).resolve()  # Resolve full path to this app.py file
CURRENT_DIR: Path = CURRENT_FILE.parent  # Folder containing app.py (e.g., RS_Engine_SHAP_Evidently)
TASK5_DIR: Path = CURRENT_DIR.parent  # Parent Task5_RS folder containing Engine/ and Dataset/
ENGINE_PATH: Path = CURRENT_DIR / "rs6_service_engine.py"  # Path to standalone RS6 engine file
DEFAULT_ENGINE_DIR: Path = TASK5_DIR / "Engine"  # Default folder for .keras, .joblib, and config JSON
DEFAULT_DATA_DIR: Path = TASK5_DIR / "Dataset"  # Default folder for reference CSV datasets


class PredictRequest(BaseModel):  # Request body schema for POST /predict
    yyyy: int = Field(..., ge=2020, le=2100, description="Target 4-digit year (e.g., 2028)")  # Target year
    mm: int = Field(..., ge=1, le=12, description="Target month (1-12)")  # Target month
    dd: int = Field(..., ge=1, le=31, description="Target day of month (1-31)")  # Target day
    hh: Union[int, str] = Field(..., description="Target hour (0-23 or '0800'/'1800')")  # Target hour


def _log_mlflow_api_event(run_suffix: str, params: Dict[str, Any], metrics: Dict[str, float]) -> None:  # Log API run to MLflow
    uri = (  # Resolve MLflow SQLite tracking URI from env or local Task5_RS/mlruns/mlflow.db
        os.environ.get("MLFLOW_TRACKING_URI")
        or f"sqlite:///{(TASK5_DIR / 'mlruns' / 'mlflow.db').as_posix()}"
    )  # End tracking URI lookup
    mlflow.set_tracking_uri(uri)  # Point MLflow client to tracking database
    mlflow.set_experiment(MLFLOW_EXP_RS6_API)  # Select or create FastAPI experiment
    with mlflow.start_run(run_name=f"{APP_VERSION_RS6}_{run_suffix}"):  # Start tracked MLflow run
        mlflow.set_tags({"module": "RS_Engine_SHAP_Evidently/app.py", "version": APP_VERSION_RS6})  # Tag run metadata
        mlflow.log_params(params)  # Record request/startup parameters
        for m_name, m_val in metrics.items():  # Iterate numeric metrics
            mlflow.log_metric(m_name, float(m_val))  # Log metric value to MLflow
    logger.info("Logged MLflow run '%s_%s' (%s).", APP_VERSION_RS6, run_suffix, uri)  # Log MLflow completion


def _load_engine() -> Any:  # Load rs6_service_engine.py and initialize RS6 engine once
    logger.info("Loading RS6 service engine from '%s' (%s).", ENGINE_PATH, APP_VERSION_RS6)  # Log load start
    if not ENGINE_PATH.exists():  # Check that rs6_service_engine.py exists in CURRENT_DIR
        logger.warning("Engine script not found at '%s'.", ENGINE_PATH)  # Log recoverable missing-file warning
        raise FileNotFoundError(f"Engine module not found: {ENGINE_PATH}")  # Raise FileNotFoundError
    spec = importlib.util.spec_from_file_location("rs6_service_engine", str(ENGINE_PATH))  # Create module spec
    if spec is None or spec.loader is None:  # Verify spec and loader are valid
        logger.warning("Failed to create import spec for '%s'.", ENGINE_PATH)  # Log spec warning
        raise ImportError(f"Cannot load spec for: {ENGINE_PATH}")  # Raise ImportError
    mod = importlib.util.module_from_spec(spec)  # Instantiate module from spec
    sys.modules["rs6_service_engine"] = mod  # Register module in sys.modules
    spec.loader.exec_module(mod)  # Execute rs6_service_engine.py code

    load_kwargs: Dict[str, Any] = {"enable_mlflow": True}  # Base arguments for engine loader
    if DEFAULT_ENGINE_DIR.exists():  # Pass local Engine/ directory if present
        load_kwargs["engine_dir"] = DEFAULT_ENGINE_DIR  # Set engine artifact folder
    if DEFAULT_DATA_DIR.exists():  # Pass local Dataset/ directory if present
        load_kwargs["data_dir"] = DEFAULT_DATA_DIR  # Set reference dataset folder

    engine = mod.load_rs6_service_engine(**load_kwargs)  # Instantiate RF + LSTM + RS6 recommendation engine
    app.state.rs_engine = engine  # Cache initialized engine on FastAPI app.state
    logger.info("RS6 service engine initialized successfully (%s).", APP_VERSION_RS6)  # Log readiness
    return engine  # Return loaded engine instance


def _execute_predict(yyyy: int, mm: int, dd: int, hh: Union[int, str], route_label: str) -> Dict[str, Any]:  # Shared prediction handler
    logger.info("%s -> yyyy=%s mm=%s dd=%s hh=%s", route_label, yyyy, mm, dd, hh)  # Log incoming query
    try:  # Use cached engine if already loaded, otherwise load lazily
        engine = app.state.rs_engine or _load_engine()  # Retrieve RS6 engine instance
        result = engine.recommend_for_user_input(yyyy, mm, dd, hh)  # Run RS6 recommendation pipeline
    except ValueError as exc:  # Return HTTP 400 for invalid calendar dates or hours
        logger.warning("Invalid input in %s: %s", route_label, exc)  # Log recoverable input warning
        raise HTTPException(status_code=400, detail=f"Invalid input fields: {exc}") from exc  # Return 400 error
    except HTTPException:  # Re-raise explicit HTTPException unchanged
        raise  # Propagate HTTPException
    except Exception as exc:  # Return HTTP 500 for unexpected runtime errors
        logger.warning("Runtime error in %s: %s", route_label, exc)  # Log runtime warning
        raise HTTPException(status_code=500, detail=str(exc)) from exc  # Return 500 error

    travel_min = float(result.get("A_estimated_travel_time_min", 0.0))  # Extract estimated travel time
    try:  # Log prediction request and travel-time metric to MLflow without failing API response
        _log_mlflow_api_event(  # Record inference run
            "predict",  # Run name suffix
            {"yyyy": yyyy, "mm": mm, "dd": dd, "hh": str(hh), "route": route_label},  # Request parameters
            {"estimated_travel_time_min": travel_min},  # Output travel time metric
        )  # End MLflow inference log
    except Exception as ml_exc:  # Catch MLflow logging issues gracefully
        logger.warning("MLflow /predict logging warning: %s", ml_exc)  # Log MLflow warning

    logger.info("%s completed (%.2f min).", route_label, travel_min)  # Log completion milestone
    return result  # Return full prediction dictionary (Outputs A, B, C, D + metadata)


@asynccontextmanager  # Async lifecycle manager for FastAPI startup and shutdown
async def lifespan(app_instance: FastAPI):  # Run startup initialization and shutdown cleanup
    loaded = False  # Track whether engine loaded cleanly on startup
    try:  # Load models and reference tables once when server starts
        _load_engine()  # Initialize RS6 engine into app.state
        loaded = True  # Mark startup load as successful
    except Exception as exc:  # Avoid crashing import/startup if paths need adjustment
        logger.warning("Startup engine load warning: %s", exc)  # Log startup warning
    try:  # Log startup readiness to MLflow
        _log_mlflow_api_event(  # Record startup run
            "startup",  # Run name suffix
            {"current_dir": str(CURRENT_DIR), "engine_path": str(ENGINE_PATH)},  # Startup parameters
            {"engine_loaded": 1.0 if loaded else 0.0},  # Startup status metric
        )  # End startup MLflow log
    except Exception as ml_exc:  # Catch MLflow connection warnings on startup
        logger.warning("MLflow startup logging warning: %s", ml_exc)  # Log MLflow warning
    yield  # Serve incoming HTTP traffic while running
    logger.info("Shutting down %s FastAPI service.", APP_VERSION_RS6)  # Log shutdown milestone


app = FastAPI(  # Instantiate FastAPI application
    title="RS6 Recommendation Service",  # Service title shown in /docs
    version=APP_VERSION_RS6,  # Service version tag
    lifespan=lifespan,  # Attach startup and shutdown lifecycle handler
)  # End FastAPI app creation
app.state.rs_engine = None  # Initialize engine placeholder on app state


@app.get("/health")  # Health check endpoint
def health() -> Dict[str, Any]:  # Report service status and whether RS6 engine is loaded
    loaded = getattr(app.state, "rs_engine", None) is not None  # Check engine readiness
    logger.info("GET /health -> engine_loaded=%s", loaded)  # Log health check
    return {"status": "ok" if loaded else "initializing", "engine_loaded": loaded}  # Return health JSON


@app.post("/predict")  # JSON-body prediction endpoint
def predict_post(req: PredictRequest) -> Dict[str, Any]:  # Accept yyyy, mm, dd, hh in JSON body and return prediction
    return _execute_predict(req.yyyy, req.mm, req.dd, req.hh, "POST /predict")  # Delegate to shared handler


@app.get("/predict")  # Query-string prediction endpoint
def predict_get(  # Accept yyyy, mm, dd, hh as URL query parameters and return prediction
    yyyy: int = Query(..., ge=2020, le=2100, description="Target 4-digit year (e.g., 2028)"),  # Year param
    mm: int = Query(..., ge=1, le=12, description="Target month (1-12)"),  # Month param
    dd: int = Query(..., ge=1, le=31, description="Target day of month (1-31)"),  # Day param
    hh: str = Query(..., description="Target hour (0-23 or '0800'/'1800')"),  # Hour param
) -> Dict[str, Any]:  # Return prediction JSON
    return _execute_predict(yyyy, mm, dd, hh, "GET /predict")  # Delegate to shared handler