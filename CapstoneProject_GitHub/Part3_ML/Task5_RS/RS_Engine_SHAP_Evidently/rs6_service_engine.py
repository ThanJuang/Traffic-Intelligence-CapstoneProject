# ==============================================================================
# Module: rs6_service_engine.py | Version: RS6_standalone_clean_v1
# Purpose: Standalone RS6 Travel Advisor engine for FastAPI (RSApp_API) with
#          exact paths, dict-safe Keras outputs, logging & MLflow tracking
# ==============================================================================

from datetime import datetime, timedelta  # Datetime arithmetic for t-1h..t+3h window
import json  # Parse model3_engine_config.json and serialize MLflow artifacts
import logging  # Standard Python logging module per coding rules
import os  # Environment variable lookup for MLflow and optional Gemini key
from pathlib import Path  # Cross-platform filesystem path handling
import tempfile  # Temporary staging directory for MLflow artifacts
from typing import Any, Dict, List, Optional, Tuple  # Explicit type annotations

import joblib  # Load travel_time_rf_engine.joblib
import numpy as np  # Numerical array and tensor operations
import pandas as pd  # Tabular data loading and feature engineering
import tensorflow as tf  # Load model3_cong_168h.keras and model3_weath_168h.keras

try:  # Safely import MLflow for optional per-inference tracking
    import mlflow  # Experiment tracking library
    MLFLOW_AVAILABLE = True  # Flag indicating MLflow is available
except ImportError:  # Fallback if MLflow is absent
    mlflow = None  # Placeholder None
    MLFLOW_AVAILABLE = False  # Flag indicating MLflow is unavailable

logger = logging.getLogger(__name__)  # Retrieve module-level logger per coding rules
logger.setLevel(logging.INFO)  # Capture INFO and WARNING log levels

ENGINE_VERSION: str = "RS6_standalone_clean_v1"  # Explicit module version tag
DEFAULT_ENGINE_DIR: Path = Path(  # Exact engine directory on disk
    r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\CapstoneProject_GitHub\Part3_ML\Task3-6_LSTM_RS\P3_T3_LSTM\model3_rs_engine"
)  # End DEFAULT_ENGINE_DIR
DEFAULT_DATA_DIR: Path = Path(  # Exact data directory on disk
    r"C:\Users\ASUS\Desktop\ML-AI\Module33_CapstoneProject\Instructions&Data"
)  # End DEFAULT_DATA_DIR

LOCKED_RS6_HYPERPARAMS: Dict[str, Any] = {  # Locked RS5/RS6 hyperparameters
    "w_cong": 0.30,  # Congestion risk weight
    "w_weath": 0.35,  # Weather risk weight
    "w_time": 0.35,  # Travel-time risk weight
    "go_threshold": 0.26,  # GO friction threshold
    "delay_improvement_margin": 0.12,  # Minimum friction drop for DELAY_RECOMMENDED
    "lookahead_hours": 3,  # Lookahead horizon (+1..+3h alongside -1h and 0h)
    "baseline_free_flow_min": 18.0,  # Baseline free-flow travel time (min)
    "max_acceptable_time_min": 55.0,  # Travel-time risk normalization cap (min)
    "no_go_storm_single_prob": 0.65,  # Single-class NO_GO threshold for squall/thunderstorm
    "no_go_snow_single_prob": 0.75,  # Single-class NO_GO threshold for heavy snow
    "no_go_extreme_compound_prob": 0.80,  # Compound storm/low-vis NO_GO threshold
    "no_go_compound_active_min": 0.40,  # Minimum active storm/snow share for compound NO_GO
    "go_congestion_tip_prob": 0.45,  # Heavy+Severe threshold for GO departure tip
    "min_time_savings_min": 3.0,  # Minimum minutes saved for time-shift recommendations
}  # End LOCKED_RS6_HYPERPARAMS


def _unwrap_keras_probs(raw_pred: Any, expected_key: str) -> np.ndarray:  # Unpack dict or array Keras prediction output
    if isinstance(raw_pred, dict):  # Handle named-output Keras dict
        if expected_key in raw_pred:  # Prefer matching output key
            return np.asarray(raw_pred[expected_key], dtype=np.float64)  # Convert selected head
        first_key = next(iter(raw_pred.keys()))  # Fallback to first dictionary key
        return np.asarray(raw_pred[first_key], dtype=np.float64)  # Convert fallback head
    return np.asarray(raw_pred, dtype=np.float64)  # Convert direct array output


def _format_shift_phrase(offset_hours: int, hour_str: str) -> str:  # Format relative departure shift text
    if offset_hours == -1:  # 1 hour earlier
        return f"1 hour earlier at {hour_str}"  # Earlier phrasing
    if offset_hours == 1:  # 1 hour later
        return f"1 hour later at {hour_str}"  # Later phrasing
    return f"at {hour_str}"  # Clock-time phrasing


def parse_strict_int(raw_token: Any, field_name: str, min_val: int, max_val: int) -> int:  # Validate bounded integer input
    token = str(raw_token).strip()  # Clean whitespace
    if not token:  # Reject blank value
        raise ValueError(f"{field_name} cannot be blank (expected {min_val} to {max_val}).")  # Raise error
    num_val = float(token)  # Parse numeric value
    if not np.isfinite(num_val) or not num_val.is_integer():  # Reject non-integers
        raise ValueError(f"{field_name} must be a whole integer ({min_val} to {max_val}), got {token!r}.")  # Raise error
    int_val = int(num_val)  # Cast to integer
    if not (min_val <= int_val <= max_val):  # Check bounds
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}, got {int_val}.")  # Raise error
    return int_val  # Return valid integer


def parse_user_datetime_inputs(yyyy: Any, mm: Any, dd: Any, hh: Any) -> datetime:  # Parse date and hour into datetime
    y_val = parse_strict_int(yyyy, "Year (yyyy)", 2020, 2100)  # Validate year
    m_val = parse_strict_int(mm, "Month (mm)", 1, 12)  # Validate month
    d_val = parse_strict_int(dd, "Day (dd)", 1, 31)  # Validate day
    h_txt = str(hh).strip().replace(":", "")  # Normalize hour string
    if len(h_txt) in (3, 4) and h_txt.endswith("00"):  # Strip trailing '00' minutes
        h_txt = h_txt[:-2]  # Keep HH prefix
    h_val = parse_strict_int(h_txt, "Hour (hh)", 0, 23)  # Validate hour 0..23
    try:  # Validate real calendar date
        return datetime(year=y_val, month=m_val, day=d_val, hour=h_val)  # Return datetime
    except ValueError as exc:  # Handle invalid calendar date
        raise ValueError(f"Invalid calendar date {y_val:04d}-{m_val:02d}-{d_val:02d}: {exc}") from exc


class CorridorFeatureBuilder:  # Builds RF93 and 168-hour LSTM feature tensors
    def __init__(
        self,
        df_rf93_ref: pd.DataFrame,  # 93-column RF reference DataFrame
        df_cleaned_ref: pd.DataFrame,  # Cleaned traffic DataFrame
        active_feature_cols: List[str],  # Active LSTM feature columns (27)
        seq_len: int = 168,  # Lookback window length (168h)
    ):
        self.df_rf93 = df_rf93_ref.copy()  # Copy RF93 table
        self.rf93_cols = list(self.df_rf93.columns)  # Preserve RF93 column order
        self.active_feature_cols = list(active_feature_cols)  # Preserve LSTM column order
        self.seq_len = int(seq_len)  # Store lookback length
        self.df_lstm_base = self._prepare_standardized_lstm_table(df_cleaned_ref)  # Build standardized baseline table
        logger.info("Initialized CorridorFeatureBuilder (RF cols=%d, LSTM seq=%dx%d).", len(self.rf93_cols), self.seq_len, len(self.active_feature_cols))

    def _prepare_standardized_lstm_table(self, df_raw: pd.DataFrame) -> pd.DataFrame:  # Standardize 27 LSTM features
        df = df_raw.copy()  # Copy raw DataFrame
        df["dt"] = pd.to_datetime(df["date_time"], errors="coerce")  # Parse timestamps
        before_cnt = len(df)  # Row count before deduplication
        df = df.dropna(subset=["dt"]).sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)  # Clean & sort
        if len(df) < before_cnt:  # Log dropped rows
            logger.warning("Dropped %d duplicate/invalid timestamp rows while building LSTM baseline table.", before_cnt - len(df))

        df["hour"] = df["dt"].dt.hour.astype(float)  # Hour 0..23
        df["day_of_week"] = df["dt"].dt.dayofweek.astype(float)  # Day 0..6
        df["is_weekend"] = (df["dt"].dt.dayofweek >= 5).astype(float)  # Weekend indicator
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)  # Hour sine
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)  # Hour cosine
        df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)  # Day-of-week sine
        df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)  # Day-of-week cosine

        df["temp_c"] = df["temp"].astype(float) - 273.15  # Kelvin to Celsius
        df["is_freezing"] = (df["temp_c"] <= 0.0).astype(float)  # Freezing flag
        df["has_rain"] = (df["rain_1h"].astype(float) > 0.0).astype(float)  # Rain flag
        df["has_snow"] = (df["snow_1h"].astype(float) > 0.0).astype(float)  # Snow flag

        w_low = df["weather_main"].fillna("Clear").astype(str).str.strip().str.lower()  # Normalize weather labels
        for w_name in [  # One-hot encode 11 weather classes
            "clear", "clouds", "drizzle", "fog", "haze",
            "mist", "rain", "smoke", "snow", "squall", "thunderstorm",
        ]:
            df[f"weather_{w_name}"] = (w_low == w_name).astype(float)  # Binary column

        desc_s = df["weather_description"].fillna("unknown").astype(str).str.strip().str.lower()  # Normalize descriptions
        freq_map = desc_s.value_counts(normalize=True).to_dict()  # Relative description frequencies
        df["weather_desc_freq"] = desc_s.map(freq_map).fillna(0.0).astype(float)  # Frequency column

        vmin, vmax = float(df["traffic_volume"].min()), float(df["traffic_volume"].max())  # Min/max volume
        df["traffic_volume_01"] = (df["traffic_volume"].astype(float) - vmin) / max(1.0, vmax - vmin)  # Scale [0, 1]

        for col in ["rain_1h", "snow_1h", "clouds_all", "hour", "day_of_week", "temp_c", "weather_desc_freq"]:  # Z-score continuous features
            mu, sd = float(df[col].mean()), float(df[col].std())  # Mean and std dev
            df[col] = (df[col] - mu) / sd if sd > 1e-8 else 0.0  # Standardize column

        df["month"] = df["dt"].dt.month  # Month helper column
        df["dow_int"] = df["dt"].dt.dayofweek  # Weekday helper column
        df["hour_int"] = df["dt"].dt.hour  # Hour helper column
        return df  # Return prepared DataFrame

    def build_rf93_row(self, target_dt: datetime) -> np.ndarray:  # Build (1, 93) feature row for target_dt
        dow, hr, mo = float(target_dt.weekday()), float(target_dt.hour), float(target_dt.month)  # Target date parts
        sub = self.df_rf93[  # Match month, weekday, and hour
            (self.df_rf93["num__month"] == mo)
            & (self.df_rf93["num__dayofweek"] == dow)
            & (self.df_rf93["num__hour"] == hr)
        ]
        if len(sub) == 0:  # Fallback to weekday + hour
            sub = self.df_rf93[(self.df_rf93["num__dayofweek"] == dow) & (self.df_rf93["num__hour"] == hr)]
        if len(sub) == 0:  # Fallback to hour
            sub = self.df_rf93[self.df_rf93["num__hour"] == hr]
        if len(sub) == 0:  # Final fallback to all rows
            sub = self.df_rf93
        vec = sub.median(numeric_only=True).reindex(self.rf93_cols).fillna(0.0)  # Median across 93 columns
        return vec.to_numpy(dtype=np.float32).reshape(1, -1)  # Return (1, 93) float32 array

    def build_lstm_168h_sequence(self, target_dt: datetime) -> np.ndarray:  # Build (1, 168, n_features) sequence
        seq_rows: List[np.ndarray] = []  # Collect 168 hourly feature vectors
        start_dt = target_dt - timedelta(hours=self.seq_len - 1)  # Start of 168h lookback window
        for step in range(self.seq_len):  # Iterate across 168 hours
            step_dt = start_dt + timedelta(hours=step)  # Step timestamp
            sub = self.df_lstm_base[  # Match month, weekday, and hour
                (self.df_lstm_base["month"] == step_dt.month)
                & (self.df_lstm_base["dow_int"] == step_dt.weekday())
                & (self.df_lstm_base["hour_int"] == step_dt.hour)
            ]
            if len(sub) == 0:  # Fallback to weekday + hour
                sub = self.df_lstm_base[
                    (self.df_lstm_base["dow_int"] == step_dt.weekday())
                    & (self.df_lstm_base["hour_int"] == step_dt.hour)
                ]
            if len(sub) == 0:  # Fallback to hour
                sub = self.df_lstm_base[self.df_lstm_base["hour_int"] == step_dt.hour]
            seq_rows.append(sub[self.active_feature_cols].mean().to_numpy(dtype=np.float32))  # Append step vector
        return np.asarray(seq_rows, dtype=np.float32).reshape(1, self.seq_len, len(self.active_feature_cols))  # Return (1, 168, F)


class Option2RecommenderSystem:  # Standalone RS6 Travel Advisor engine for FastAPI
    WEATHER_SEVERITY: Dict[str, float] = {  # Normalized weather risk weights
        "Clear": 0.00, "Clouds": 0.10, "Haze": 0.25, "Mist": 0.30,
        "Drizzle": 0.35, "Fog": 0.50, "Smoke": 0.50, "Rain": 0.60,
        "Thunderstorm": 0.85, "Squall": 0.90, "Snow": 0.90,
    }  # End WEATHER_SEVERITY

    CONGESTION_SEVERITY: Dict[str, float] = {  # Normalized congestion risk weights
        "Free-Flow": 0.00, "Moderate": 0.30, "Heavy": 0.70, "Severe": 1.00,
    }  # End CONGESTION_SEVERITY

    SHAP_FEATURE_NAMES: List[str] = [  # 16 features for friction/SHAP
        "travel_time_min",
        "cong_Free-Flow", "cong_Heavy", "cong_Moderate", "cong_Severe",
        "weath_Clear", "weath_Clouds", "weath_Drizzle", "weath_Fog", "weath_Haze",
        "weath_Mist", "weath_Rain", "weath_Smoke", "weath_Snow", "weath_Squall", "weath_Thunderstorm",
    ]  # End SHAP_FEATURE_NAMES

    def __init__(
        self,
        rf_model: Any,  # Loaded RF travel-time regressor
        cong_model: Any,  # Loaded Model 3 Congestion LSTM
        weath_model: Any,  # Loaded Model 3 Weather LSTM
        config: Dict[str, Any],  # Loaded engine config dictionary
        feature_builder: CorridorFeatureBuilder,  # Configured feature builder
        hyperparams: Optional[Dict[str, Any]] = None,  # Optional hyperparameter overrides
        enable_mlflow: bool = False,  # Optional per-request MLflow logging
        mlflow_tracking_uri: Optional[str] = None,  # Optional MLflow tracking URI
    ):
        self.version = ENGINE_VERSION  # Standalone version tag
        self.rf_model = rf_model  # Store RF model
        self.cong_model = cong_model  # Store Congestion LSTM
        self.weath_model = weath_model  # Store Weather LSTM
        self.config = config or {}  # Store config
        self.feature_builder = feature_builder  # Store feature builder
        self.hp: Dict[str, Any] = {**LOCKED_RS6_HYPERPARAMS, **(hyperparams or {})}  # Merge locked hyperparameters
        self.enable_mlflow = bool(enable_mlflow)  # Store MLflow flag
        self.mlflow_tracking_uri = mlflow_tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow_rs.db"  # MLflow URI
        self.cong_classes: List[str] = list(self.config.get("congestion_classes", ["Free-Flow", "Heavy", "Moderate", "Severe"]))  # Congestion classes
        self.weath_classes: List[str] = list(  # Weather classes
            self.config.get(
                "weather_classes",
                ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"],
            )
        )  # End weath_classes
        logger.info("Initialized %s (enable_mlflow=%s).", self.version, self.enable_mlflow)  # Log initialization

    @staticmethod
    def _top_k_probs(probs: np.ndarray, labels: List[str], k: int = 3) -> List[Dict[str, Any]]:  # Top-k probabilities
        arr = np.asarray(probs, dtype=np.float64).reshape(-1)  # Flatten vector
        top_i = np.argsort(arr)[::-1][:k]  # Sort descending and slice top k
        return [  # Format label and percentage
            {"label": labels[int(i)], "probability_pct": round(float(arr[int(i)]) * 100.0, 2)}
            for i in top_i if int(i) < len(labels)
        ]  # End comprehension

    def slot_to_feature_vector(self, slot_pred: Dict[str, Any]) -> np.ndarray:  # Build 16-element feature vector
        cm = slot_pred.get("congestion_probs_full", {})  # Congestion probabilities
        wm = slot_pred.get("weather_probs_full", {})  # Weather probabilities
        vec = [float(slot_pred.get("estimated_travel_time_min", self.hp["baseline_free_flow_min"]))]  # Travel time
        vec.extend(float(cm.get(c, 0.0)) for c in self.cong_classes)  # Congestion probabilities
        vec.extend(float(wm.get(w, 0.0)) for w in self.weath_classes)  # Weather probabilities
        return np.asarray(vec, dtype=np.float64)  # Return 1D float64 vector

    def score_from_feature_vector(self, X: np.ndarray) -> np.ndarray:  # Compute friction score [0, 1]
        x_arr = np.asarray(X, dtype=np.float64)  # Convert to float64
        if x_arr.ndim == 1:  # Reshape 1D sample to (1, F)
            x_arr = x_arr.reshape(1, -1)
        travel_time = x_arr[:, 0]  # Travel time column
        cong_probs = x_arr[:, 1:5]  # Congestion probability columns
        weath_probs = x_arr[:, 5:16]  # Weather probability columns
        cong_w = np.array([self.CONGESTION_SEVERITY.get(c, 0.0) for c in self.cong_classes], dtype=np.float64)  # Congestion weights
        weath_w = np.array([self.WEATHER_SEVERITY.get(w, 0.0) for w in self.weath_classes], dtype=np.float64)  # Weather weights
        cong_risk = cong_probs @ cong_w  # Weighted congestion risk
        weath_risk = weath_probs @ weath_w  # Weighted weather risk
        base_min = float(self.hp["baseline_free_flow_min"])  # Baseline minutes
        max_min = float(self.hp["max_acceptable_time_min"])  # Max minutes
        time_risk = np.clip((travel_time - base_min) / max(1.0, max_min - base_min), 0.0, 1.0)  # Normalized time risk
        friction = (
            float(self.hp["w_cong"]) * cong_risk
            + float(self.hp["w_weath"]) * weath_risk
            + float(self.hp["w_time"]) * time_risk
        )  # Composite friction score
        return np.round(friction, 4)  # Return rounded score

    def check_extreme_weather_no_go(self, weath_probs_full: Dict[str, float]) -> Tuple[bool, str]:  # Pure-weather NO_GO check
        p_snow = float(weath_probs_full.get("Snow", 0.0))  # Snow probability
        p_squall = float(weath_probs_full.get("Squall", 0.0))  # Squall probability
        p_storm = float(weath_probs_full.get("Thunderstorm", 0.0))  # Thunderstorm probability
        p_fog = float(weath_probs_full.get("Fog", 0.0))  # Fog probability
        p_smoke = float(weath_probs_full.get("Smoke", 0.0))  # Smoke probability

        if p_squall >= float(self.hp["no_go_storm_single_prob"]):  # Squall override
            return True, f"Extreme squall hazard ({p_squall * 100:.1f}%)"
        if p_storm >= float(self.hp["no_go_storm_single_prob"]):  # Thunderstorm override
            return True, f"Extreme thunderstorm hazard ({p_storm * 100:.1f}%)"
        if p_snow >= float(self.hp["no_go_snow_single_prob"]):  # Heavy snow override
            return True, f"Extreme heavy snow hazard ({p_snow * 100:.1f}%)"

        active_storm_snow = p_snow + p_squall + p_storm  # Active storm/snow share
        compound_hazard = active_storm_snow + p_fog + p_smoke  # Compound hazard share
        if compound_hazard >= float(self.hp["no_go_extreme_compound_prob"]) and active_storm_snow >= float(self.hp["no_go_compound_active_min"]):
            return True, f"Extreme compound storm/low-visibility hazard ({compound_hazard * 100:.1f}%)"
        return False, ""  # Safe weather

    def predict_window(self, target_dt: datetime) -> List[Dict[str, Any]]:  # Predict bidirectional window [-1, 0, +1, +2, +3]h
        horizon = int(self.hp["lookahead_hours"])  # Lookahead hours (3)
        offsets = [-1] + list(range(horizon + 1))  # [-1, 0, 1, 2, 3]
        timestamps = [target_dt + timedelta(hours=h) for h in offsets]  # Candidate timestamps
        rf_batch = np.vstack([self.feature_builder.build_rf93_row(dt) for dt in timestamps])  # (5, 93)
        lstm_batch = np.vstack([self.feature_builder.build_lstm_168h_sequence(dt) for dt in timestamps])  # (5, 168, F)

        travel_times = np.asarray(self.rf_model.predict(rf_batch), dtype=np.float64).reshape(-1)  # Travel times (min)
        weath_raw = self.weath_model.predict(lstm_batch, verbose=0)  # Raw weather prediction
        cong_raw = self.cong_model.predict(lstm_batch, verbose=0)  # Raw congestion prediction
        weath_probs_batch = _unwrap_keras_probs(weath_raw, "weather_out")  # Unpacked (5, 11) weather probs
        cong_probs_batch = _unwrap_keras_probs(cong_raw, "congestion_out")  # Unpacked (5, 4) congestion probs

        window_preds: List[Dict[str, Any]] = []  # Window prediction list
        for idx, dt in enumerate(timestamps):  # Package each slot
            w_probs = np.asarray(weath_probs_batch[idx], dtype=np.float64).reshape(-1)  # Weather vector
            c_probs = np.asarray(cong_probs_batch[idx], dtype=np.float64).reshape(-1)  # Congestion vector
            window_preds.append({
                "datetime": dt.strftime("%Y-%m-%d %H:%M"),
                "day_name": dt.strftime("%A"),
                "is_weekend": bool(dt.weekday() >= 5),
                "hour_str": dt.strftime("%H%M"),
                "offset_hours": offsets[idx],
                "estimated_travel_time_min": round(float(travel_times[idx]), 2),
                "weather_top3": self._top_k_probs(w_probs, self.weath_classes, k=3),
                "congestion_top3": self._top_k_probs(c_probs, self.cong_classes, k=3),
                "weather_probs_full": dict(zip(self.weath_classes, [float(p) for p in w_probs])),
                "congestion_probs_full": dict(zip(self.cong_classes, [float(p) for p in c_probs])),
            })
        return window_preds  # Return 5 slots

    def evaluate_window(self, window_preds: List[Dict[str, Any]]) -> Dict[str, Any]:  # Score window & choose decision
        scored_slots: List[Dict[str, Any]] = []  # Scored slot list
        for slot in window_preds:  # Score every slot
            vec = self.slot_to_feature_vector(slot)  # 16-feature vector
            f_score = float(self.score_from_feature_vector(vec)[0])  # Friction score
            is_no_go, no_go_reason = self.check_extreme_weather_no_go(slot["weather_probs_full"])  # NO_GO check
            c_map = slot["congestion_probs_full"]  # Congestion probabilities
            high_cong_prob = float(c_map.get("Severe", 0.0)) + float(c_map.get("Heavy", 0.0))  # Severe + Heavy prob
            scored_slots.append({
                **slot,
                "friction_score": f_score,
                "is_no_go": is_no_go,
                "no_go_reason": no_go_reason,
                "severe_prob": float(c_map.get("Severe", 0.0)),
                "high_cong_prob": high_cong_prob,
            })

        requested = next((s for s in scored_slots if s["offset_hours"] == 0), scored_slots[0])  # Requested hour slot
        req_time = float(requested["estimated_travel_time_min"])  # Requested travel time
        min_saved = float(self.hp.get("min_time_savings_min", 3.0))  # Minimum savings threshold

        faster_safe_alts = [  # Strictly faster safe alternatives
            s for s in scored_slots
            if s["offset_hours"] != 0
            and not s["is_no_go"]
            and (req_time - float(s["estimated_travel_time_min"])) >= min_saved
        ]
        best_faster_alt = min(faster_safe_alts, key=lambda s: s["friction_score"]) if faster_safe_alts else None

        tip_thresh = float(self.hp.get("go_congestion_tip_prob", 0.45))  # GO tip threshold
        go_tip_alt = None  # Optional GO tip slot
        caution_hint_alt = None  # Optional CAUTION hint slot

        if requested["is_no_go"]:  # Priority 1: NO_GO
            decision_code = "NO_GO"
            chosen_alt = None
        elif requested["friction_score"] <= float(self.hp["go_threshold"]):  # Priority 2: GO
            decision_code = "GO"
            chosen_alt = None
            if requested["high_cong_prob"] >= tip_thresh and faster_safe_alts:
                lowest_cong_alt = min(faster_safe_alts, key=lambda s: s["high_cong_prob"])
                if (requested["high_cong_prob"] - lowest_cong_alt["high_cong_prob"]) >= 0.12:
                    go_tip_alt = lowest_cong_alt
        elif best_faster_alt is not None and (requested["friction_score"] - best_faster_alt["friction_score"]) >= float(self.hp["delay_improvement_margin"]):
            decision_code = "DELAY_RECOMMENDED"  # Priority 3: DELAY_RECOMMENDED
            chosen_alt = best_faster_alt
        else:  # Priority 4: CAUTION
            decision_code = "CAUTION"
            chosen_alt = None
            if best_faster_alt is not None:
                caution_hint_alt = best_faster_alt

        return {
            "decision_code": decision_code,
            "requested_slot": requested,
            "recommended_alternative": chosen_alt,
            "go_tip_alternative": go_tip_alt,
            "caution_hint_alternative": caution_hint_alt,
            "all_evaluated_slots": scored_slots,
        }

    def build_deterministic_text(self, decision: Dict[str, Any]) -> str:  # Build grounded recommendation text
        code = decision["decision_code"]  # Decision code
        req = decision["requested_slot"]  # Requested slot
        alt = decision["recommended_alternative"]  # Delay alternative
        tip_alt = decision.get("go_tip_alternative")  # GO tip slot
        hint_alt = decision.get("caution_hint_alternative")  # CAUTION hint slot

        top_cong = req["congestion_top3"][0]["label"].lower()  # Top congestion label
        top_weath = req["weather_top3"][0]["label"].lower()  # Top weather label
        adverse_weath = [  # Adverse weather (>= 10%)
            w["label"].lower() for w in req["weather_top3"]
            if w["label"] not in {"Clear", "Clouds"} and w["probability_pct"] >= 10.0
        ]

        if code == "NO_GO":  # NO_GO phrasing
            return f"No-Go. {req['no_go_reason']}. Postpone travel until severe weather clears."

        if code == "GO":  # GO phrasing
            if adverse_weath:
                base_msg = f"Go, it’s a good time to travel with {top_cong} traffic, though watch for {adverse_weath[0]}."
            elif top_weath == "clear" and req["high_cong_prob"] < 0.35:
                base_msg = "Go, it’s a good time. Traffic is light to moderate and weather is clear."
            else:
                base_msg = f"Go, it’s a good time to travel with {top_cong} traffic and {top_weath} weather."

            if tip_alt is not None:
                shift_txt = _format_shift_phrase(int(tip_alt["offset_hours"]), tip_alt["hour_str"])
                req_pct = round(req["high_cong_prob"] * 100.0, 1)
                alt_pct = round(tip_alt["high_cong_prob"] * 100.0, 1)
                return f"{base_msg} Leaving {shift_txt} lowers heavy/severe congestion risk from {req_pct}% to {alt_pct}%."
            return base_msg

        if adverse_weath:  # Weather clause for DELAY_RECOMMENDED / CAUTION
            weath_clause = f"high chance of {adverse_weath[0]}"
        elif top_weath in {"clear", "clouds"}:
            weath_clause = f"{top_weath} weather"
        else:
            weath_clause = "mild weather"

        if code == "DELAY_RECOMMENDED" and alt is not None:  # DELAY_RECOMMENDED phrasing
            shift_txt = _format_shift_phrase(int(alt["offset_hours"]), alt["hour_str"])
            return (
                f"{top_cong.capitalize()} traffic with {weath_clause}. "
                f"Consider leaving {shift_txt} (est. {alt['estimated_travel_time_min']:.1f} min vs. "
                f"{req['estimated_travel_time_min']:.1f} min now)."
            )

        if adverse_weath:  # CAUTION phrasing
            caution_msg = f"Go with caution due to {top_cong} traffic and {weath_clause}; allow extra travel time."
        else:
            caution_msg = f"Go with caution due to {top_cong} traffic ({weath_clause} is favorable); allow extra travel time."

        if hint_alt is not None:  # Optional faster alternative hint
            shift_txt = _format_shift_phrase(int(hint_alt["offset_hours"]), hint_alt["hour_str"])
            caution_msg += (
                f" Leaving {shift_txt} is faster at {hint_alt['estimated_travel_time_min']:.1f} min "
                f"vs. {req['estimated_travel_time_min']:.1f} min now."
            )
        return caution_msg

    def _log_inference_to_mlflow(self, payload: Dict[str, Any]) -> None:  # Optional MLflow logging
        if not (self.enable_mlflow and MLFLOW_AVAILABLE and mlflow is not None):
            return
        try:  # Guard inference against MLflow tracking issues
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            mlflow.set_experiment("P3T5_RecommendationSystem_RS6_Service")
            meta = payload["decision_metadata"]
            run_name = f"{self.version}_{payload['query_datetime'].replace(' ', '_').replace(':', '')}"
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tags({"engine_version": self.version, "decision_code": meta["decision_code"]})
                mlflow.log_param("query_datetime", payload["query_datetime"])
                mlflow.log_metric("estimated_travel_time_min", float(payload["A_estimated_travel_time_min"]))
                mlflow.log_metric("requested_friction_score", float(meta["requested_friction_score"]))
                with tempfile.TemporaryDirectory() as tmp_dir:
                    out_path = Path(tmp_dir) / "rs6_service_response.json"
                    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
                    mlflow.log_artifact(str(out_path), artifact_path="rs6_service_runs")
            logger.info("Logged %s inference for %s to MLflow.", self.version, payload["query_datetime"])
        except Exception as exc:
            logger.warning("MLflow logging skipped on %s: %s", payload["query_datetime"], exc)

    def recommend_from_window(self, window_preds: List[Dict[str, Any]]) -> Dict[str, Any]:  # Format Outputs A..D
        decision = self.evaluate_window(window_preds)  # Evaluate slots
        rec_text = self.build_deterministic_text(decision)  # Build recommendation text
        req = decision["requested_slot"]  # Requested slot
        payload: Dict[str, Any] = {
            "engine_version": self.version,
            "query_datetime": req["datetime"],
            "day_of_week": f"{req['day_name']} ({'Weekend' if req['is_weekend'] else 'Weekday'})",
            "A_estimated_travel_time_min": req["estimated_travel_time_min"],
            "B_weather_top3": req["weather_top3"],
            "C_congestion_top3": req["congestion_top3"],
            "D_recommended_action": rec_text,
            "decision_metadata": {
                "decision_code": decision["decision_code"],
                "requested_friction_score": req["friction_score"],
                "no_go_reason": req["no_go_reason"],
                "recommended_alternative": decision["recommended_alternative"],
                "go_tip_alternative": decision.get("go_tip_alternative"),
                "caution_hint_alternative": decision.get("caution_hint_alternative"),
            },
        }
        logger.info(
            "Generated %s recommendation for %s | travel_time=%.2f min | action=%s",
            self.version, req["datetime"], req["estimated_travel_time_min"], decision["decision_code"],
        )
        self._log_inference_to_mlflow(payload)
        return payload

    def recommend_for_datetime(self, target_dt: datetime) -> Dict[str, Any]:  # Predict & recommend for datetime
        return self.recommend_from_window(self.predict_window(target_dt))

    def recommend_for_user_input(self, yyyy: Any, mm: Any, dd: Any, hh: Any) -> Dict[str, Any]:  # Predict & recommend for y/m/d/h
        return self.recommend_for_datetime(parse_user_datetime_inputs(yyyy, mm, dd, hh))


def load_rs6_service_engine(  # Factory loader using exact paths & filenames from user
    engine_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    hp_override: Optional[Dict[str, Any]] = None,
    enable_mlflow: bool = False,
    mlflow_tracking_uri: Optional[str] = None,
) -> Option2RecommenderSystem:
    eng_dir = Path(engine_dir or os.environ.get("RS6_ENGINE_DIR") or DEFAULT_ENGINE_DIR)  # Resolve engine dir
    dat_dir = Path(data_dir or os.environ.get("RS6_DATA_DIR") or DEFAULT_DATA_DIR)  # Resolve data dir
    logger.info("Loading %s from engine_dir=%r, data_dir=%r.", ENGINE_VERSION, str(eng_dir), str(dat_dir))

    cfg_path = eng_dir / "model3_engine_config.json"  # Exact config path
    rf_path = eng_dir / "travel_time_rf_engine.joblib"  # Exact RF model path
    cong_path = eng_dir / "model3_cong_168h.keras"  # Exact congestion LSTM path
    weath_path = eng_dir / "model3_weath_168h.keras"  # Exact weather LSTM path

    rf93_path = dat_dir / "Traffic_Volume_RF93column.csv"  # Exact RF93 CSV path
    cleaned_path = dat_dir / "Traffic_Volume_Cleaned.xls"  # Exact cleaned dataset path

    config = json.loads(cfg_path.read_text(encoding="utf-8"))  # Load config JSON
    rf_model = joblib.load(rf_path)  # Load RF model
    cong_model = tf.keras.models.load_model(str(cong_path), compile=False)  # Load congestion LSTM
    weath_model = tf.keras.models.load_model(str(weath_path), compile=False)  # Load weather LSTM

    df_rf93 = pd.read_csv(rf93_path)  # Load RF93 DataFrame
    df_cleaned = pd.read_csv(cleaned_path)  # Load cleaned DataFrame
    logger.info("Loaded exact artifacts: RF93=%s, Cleaned=%s.", df_rf93.shape, df_cleaned.shape)

    active_cols = list(config.get("active_feature_cols") or config.get("input_features") or [])  # Active features
    if not active_cols:  # Fallback to canonical 27 features if omitted
        active_cols = [
            "rain_1h", "snow_1h", "clouds_all", "hour", "day_of_week", "is_weekend",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "temp_c", "is_freezing",
            "has_rain", "has_snow", "weather_clear", "weather_clouds", "weather_drizzle",
            "weather_fog", "weather_haze", "weather_mist", "weather_rain", "weather_smoke",
            "weather_snow", "weather_squall", "weather_thunderstorm", "weather_desc_freq", "traffic_volume_01",
        ]

    builder = CorridorFeatureBuilder(
        df_rf93_ref=df_rf93,
        df_cleaned_ref=df_cleaned,
        active_feature_cols=active_cols,
        seq_len=int(config.get("seq_len", 168)),
    )
    merged_hp: Dict[str, Any] = {**LOCKED_RS6_HYPERPARAMS, **(hp_override or {})}  # Merge hyperparameters
    engine = Option2RecommenderSystem(
        rf_model=rf_model,
        cong_model=cong_model,
        weath_model=weath_model,
        config=config,
        feature_builder=builder,
        hyperparams=merged_hp,
        enable_mlflow=enable_mlflow,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    logger.info("Ready to serve %s for FastAPI.", ENGINE_VERSION)
    return engine
