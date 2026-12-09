# ==============================================================================
# Module: rs6_evidently_monitor.py | Version: RS6_evidently_v3
# Purpose: Standalone Evidently AI drift monitor for RS6 outputs (travel time,
#          congestion, weather) with Option C gating (retrain when ANY of the
#          3 output groups drifts), HTML/JSON reports & MLflow logging
# ==============================================================================

from datetime import datetime
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False

try:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    EVIDENTLY_V07 = True
except ImportError:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
        DataDefinition = None
        Dataset = None
        EVIDENTLY_V07 = False
    except ImportError as exc:
        raise ImportError('Evidently is not installed. Run `pip install evidently`.') from exc

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    _ev_h = logging.StreamHandler(sys.stdout)
    _ev_h.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(name)s | %(message)s'))
    logger.addHandler(_ev_h)

MONITOR_VERSION: str = 'RS6_evidently_v3'
BASE_RS_DIR: Path = Path(r'C:\Users\ASUS\NUS Notebooks\M33_CapstoneProject\capstone_part3_RS')
ENGINE_MODULE_PATH: Path = BASE_RS_DIR / 'rs6_service_engine.py'
DEFAULT_REPORT_DIR: Path = BASE_RS_DIR / 'evidently_reports'
DEFAULT_MLFLOW_URI: str = 'sqlite:///C:/Users/ASUS/NUS Notebooks/M33_CapstoneProject/capstone_part3_RS/mlflow_rs.db'
DEFAULT_MLFLOW_EXP: str = 'P3T5_RecommendationSystem_RS6_Evidently'

OUTPUT_GROUPS: Dict[str, List[str]] = {
    'travel_time': ['estimated_travel_time_min'],
    'congestion': ['top_congestion_label', 'top_congestion_prob_pct', 'cong_severe_prob_pct', 'cong_heavy_prob_pct'],
    'weather': ['top_weather_label', 'top_weather_prob_pct', 'weath_clear_prob_pct', 'weath_rain_snow_prob_pct'],
}
MONITORED_OUTPUT_COLS: List[str] = [c for cols in OUTPUT_GROUPS.values() for c in cols]

OPTION_C_CONFIG: Dict[str, Any] = {
    'alert_drift_share': 0.25,
    'retrain_on_any_output_group': True,
}

DEFAULT_REF_TIMESTAMPS: List[datetime] = [
    datetime(2028, 10, 3, 20, 0), datetime(2028, 1, 26, 7, 0), datetime(2028, 9, 1, 6, 0), datetime(2028, 1, 26, 6, 0),
    datetime(2029, 4, 26, 19, 0), datetime(2028, 8, 11, 9, 0), datetime(2027, 12, 26, 9, 0), datetime(2028, 2, 5, 8, 0),
]

DEFAULT_CUR_TIMESTAMPS: List[datetime] = [
    datetime(2028, 10, 5, 18, 0), datetime(2028, 10, 6, 8, 0), datetime(2028, 10, 6, 18, 0), datetime(2028, 7, 15, 17, 0),
    datetime(2028, 12, 22, 18, 0), datetime(2028, 3, 10, 8, 0), datetime(2028, 6, 20, 16, 0), datetime(2028, 11, 24, 17, 0),
]

def load_standalone_rs6_engine(engine_path: Path = ENGINE_MODULE_PATH) -> Any:
    if not engine_path.exists():
        raise FileNotFoundError(f'Standalone RS6 engine not found: {engine_path}')
    spec = importlib.util.spec_from_file_location('rs6_service_engine', str(engine_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load spec for {engine_path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['rs6_service_engine'] = mod
    spec.loader.exec_module(mod)
    engine = mod.load_rs6_service_engine(enable_mlflow=False)
    logger.info('Loaded standalone RS6 engine (%s) for Evidently monitoring.', getattr(engine, 'version', 'RS6'))
    return engine

def outputs_to_monitoring_df(rs_engine: Any, timestamps: List[datetime]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dt in timestamps:
        res = rs_engine.recommend_for_datetime(dt)
        w_top = res['B_weather_top3'][0]
        c_top = res['C_congestion_top3'][0]
        w_probs = {item['label']: float(item['probability_pct']) for item in res['B_weather_top3']}
        c_probs = {item['label']: float(item['probability_pct']) for item in res['C_congestion_top3']}
        rows.append({
            'query_datetime': res['query_datetime'],
            'estimated_travel_time_min': float(res['A_estimated_travel_time_min']),
            'top_congestion_label': str(c_top['label']),
            'top_congestion_prob_pct': float(c_top['probability_pct']),
            'cong_severe_prob_pct': float(c_probs.get('Severe', 0.0)),
            'cong_heavy_prob_pct': float(c_probs.get('Heavy', 0.0)),
            'top_weather_label': str(w_top['label']),
            'top_weather_prob_pct': float(w_top['probability_pct']),
            'weath_clear_prob_pct': float(w_probs.get('Clear', 0.0)),
            'weath_rain_snow_prob_pct': float(w_probs.get('Rain', 0.0) + w_probs.get('Snow', 0.0)),
        })
    return pd.DataFrame(rows)

def make_synthetic_drifted_batch(cur_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drifted = cur_df.copy()
    drifted['estimated_travel_time_min'] = np.round(drifted['estimated_travel_time_min'] * 1.45 + 9.0, 2)
    drifted['top_congestion_label'] = 'Severe'
    drifted['top_congestion_prob_pct'] = np.clip(np.round(rng.uniform(78.0, 96.0, size=len(drifted)), 2), 0.0, 100.0)
    drifted['cong_severe_prob_pct'] = drifted['top_congestion_prob_pct']
    drifted['top_weather_label'] = 'Snow'
    drifted['top_weather_prob_pct'] = np.clip(np.round(rng.uniform(55.0, 85.0, size=len(drifted)), 2), 0.0, 100.0)
    drifted['weath_rain_snow_prob_pct'] = drifted['top_weather_prob_pct']
    return drifted

def _run_evidently_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, cols: List[str], html_out: Optional[Path] = None) -> Tuple[float, List[str], Dict[str, float]]:
    r_sub = ref_df[cols].copy()
    c_sub = cur_df[cols].copy()
    report = Report([DataDriftPreset()])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='divide by zero encountered in divide', category=RuntimeWarning)
        if EVIDENTLY_V07 and Dataset is not None and DataDefinition is not None:
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(r_sub[c])]
            cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(r_sub[c])]
            schema = DataDefinition(numerical_columns=num_cols, categorical_columns=cat_cols)
            ref_ds = Dataset.from_pandas(r_sub, data_definition=schema)
            cur_ds = Dataset.from_pandas(c_sub, data_definition=schema)
            snapshot = report.run(cur_ds, ref_ds)
            if html_out is not None:
                snapshot.save_html(str(html_out))
            payload = snapshot.dict() if hasattr(snapshot, 'dict') else {}
        else:
            snapshot = report.run(reference_data=r_sub, current_data=c_sub)
            if html_out is not None:
                snapshot.save_html(str(html_out))
            payload = snapshot.as_dict() if hasattr(snapshot, 'as_dict') else {}
    drifted_cols: List[str] = []
    scores_map: Dict[str, float] = {}
    for m in (payload.get('metrics', []) if isinstance(payload, dict) else []):
        res = m.get('result', {}) if isinstance(m, dict) else {}
        drift_by_cols = res.get('drift_by_columns', {})
        if isinstance(drift_by_cols, dict) and drift_by_cols:
            for col_name, info in drift_by_cols.items():
                if isinstance(info, dict):
                    if info.get('drift_score') is not None:
                        scores_map[str(col_name)] = round(float(info['drift_score']), 6)
                    if bool(info.get('drift_detected', False)) and str(col_name) not in drifted_cols:
                        drifted_cols.append(str(col_name))
        m_name = str(m.get('metric_name', '') or m.get('type', ''))
        if 'drift' in m_name.lower() and 'column' in res and isinstance(res['column'], str):
            col_n = res['column']
            if col_n in cols:
                if res.get('p_value') is not None:
                    p_val = float(res['p_value'])
                    scores_map[col_n] = round(p_val, 6)
                    if p_val < 0.05 and col_n not in drifted_cols:
                        drifted_cols.append(col_n)
                elif bool(res.get('drift_detected', False)) and col_n not in drifted_cols:
                    drifted_cols.append(col_n)
    if not drifted_cols:
        for col in cols:
            if pd.api.types.is_numeric_dtype(r_sub[col]):
                ref_std = max(1e-6, float(r_sub[col].std()))
                shift_z = abs(float(c_sub[col].mean()) - float(r_sub[col].mean())) / ref_std
                scores_map[col] = round(shift_z, 4)
                if shift_z >= 1.5:
                    drifted_cols.append(col)
            else:
                if c_sub[col].mode().iloc[0] != r_sub[col].mode().iloc[0]:
                    drifted_cols.append(col)
    drift_share = round(len(drifted_cols) / max(1, len(cols)), 4)
    return drift_share, drifted_cols, scores_map

def evaluate_option_c_gate(drift_share: float, drifted_cols: List[str], cfg: Dict[str, Any] = OPTION_C_CONFIG) -> Dict[str, Any]:
    alert_thresh = float(cfg['alert_drift_share'])
    retrain_on_any = bool(cfg.get('retrain_on_any_output_group', True))
    drifted_groups = [g for g, g_cols in OUTPUT_GROUPS.items() if any(c in drifted_cols for c in g_cols)]
    if retrain_on_any and len(drifted_groups) >= 1:
        status = 'DRIFT_TRIGGER_RETRAIN'
        user_message = 'Drifted detected: Triggering retraining'
        retrain_triggered = True
        investigation_required = True
    elif drift_share >= alert_thresh:
        status = 'ALERT_INVESTIGATION'
        user_message = 'system requires investigation'
        retrain_triggered = False
        investigation_required = True
    else:
        status = 'PASS'
        user_message = 'PASS'
        retrain_triggered = False
        investigation_required = False
    return {
        'status': status,
        'user_message': user_message,
        'drift_share': drift_share,
        'alert_threshold': alert_thresh,
        'drifted_output_groups': drifted_groups,
        'drifted_columns': drifted_cols,
        'investigation_required': investigation_required,
        'retrain_triggered': retrain_triggered,
    }

def run_evidently_drift_check(
    rs_engine: Optional[Any] = None,
    ref_timestamps: List[datetime] = DEFAULT_REF_TIMESTAMPS,
    cur_timestamps: List[datetime] = DEFAULT_CUR_TIMESTAMPS,
    cur_df_override: Optional[pd.DataFrame] = None,
    scenario_tag: str = 'live_window',
    report_dir: Path = DEFAULT_REPORT_DIR,
    mlflow_uri: str = DEFAULT_MLFLOW_URI,
    mlflow_exp: str = DEFAULT_MLFLOW_EXP,
) -> Dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    engine = rs_engine if rs_engine is not None else load_standalone_rs6_engine()
    ref_df = outputs_to_monitoring_df(engine, ref_timestamps)
    cur_df = cur_df_override.copy() if cur_df_override is not None else outputs_to_monitoring_df(engine, cur_timestamps)
    html_path = report_dir / f'evidently_rs6_{scenario_tag}.html'
    drift_share, drifted_cols, scores_map = _run_evidently_drift(ref_df, cur_df, MONITORED_OUTPUT_COLS, html_out=html_path)
    gate = evaluate_option_c_gate(drift_share, drifted_cols, OPTION_C_CONFIG)
    trigger_file = report_dir / 'retrain_trigger.json'
    if gate['retrain_triggered']:
        trigger_payload = {
            'triggered': True,
            'scenario': scenario_tag,
            'status': gate['status'],
            'message': gate['user_message'],
            'drift_share': drift_share,
            'drifted_output_groups': gate['drifted_output_groups'],
            'drifted_columns': drifted_cols,
            'retrain_targets': ['CapStone_P3_T1_rgs2 (RF travel time)', 'P3_LSTM_model3 (Congestion & Weather LSTMs)'],
        }
        trigger_file.write_text(json.dumps(trigger_payload, indent=2), encoding='utf-8')
        logger.warning('%s (scenario=%s, drift_share=%.2f, groups=%s).', gate['user_message'], scenario_tag, drift_share, gate['drifted_output_groups'])
    elif gate['investigation_required']:
        logger.warning('Evidently status=%s: %s (scenario=%s, drift_share=%.2f).', gate['status'], gate['user_message'], scenario_tag, drift_share)
    else:
        logger.info('Evidently status=PASS (scenario=%s, drift_share=%.2f).', scenario_tag, drift_share)
    summary_json_path = report_dir / f'evidently_summary_{scenario_tag}.json'
    full_summary = {
        'monitor_version': MONITOR_VERSION,
        'scenario': scenario_tag,
        'reference_rows': len(ref_df),
        'current_rows': len(cur_df),
        'html_report': str(html_path),
        'trigger_file': str(trigger_file) if gate['retrain_triggered'] else None,
        'gate': gate,
        'column_scores': scores_map,
    }
    summary_json_path.write_text(json.dumps(full_summary, indent=2), encoding='utf-8')
    if MLFLOW_AVAILABLE and mlflow is not None:
        try:
            mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI') or mlflow_uri)
            mlflow.set_experiment(mlflow_exp)
            with mlflow.start_run(run_name=f'{MONITOR_VERSION}_{scenario_tag}') as run:
                mlflow.set_tags({
                    'monitor_version': MONITOR_VERSION,
                    'scenario': scenario_tag,
                    'option_c_status': gate['status'],
                    'option_c_message': gate['user_message'],
                    'drifted_output_groups': ','.join(gate['drifted_output_groups']),
                })
                mlflow.log_params({
                    'alert_drift_share': OPTION_C_CONFIG['alert_drift_share'],
                    'retrain_on_any_output_group': OPTION_C_CONFIG['retrain_on_any_output_group'],
                    'monitored_cols_count': len(MONITORED_OUTPUT_COLS),
                })
                mlflow.log_metrics({
                    'drift_share': float(drift_share),
                    'drifted_cols_count': float(len(drifted_cols)),
                    'drifted_groups_count': float(len(gate['drifted_output_groups'])),
                    'investigation_required': 1.0 if gate['investigation_required'] else 0.0,
                    'retrain_triggered': 1.0 if gate['retrain_triggered'] else 0.0,
                })
                mlflow.log_artifact(str(html_path), artifact_path='evidently_reports')
                mlflow.log_artifact(str(summary_json_path), artifact_path='evidently_reports')
                if gate['retrain_triggered'] and trigger_file.exists():
                    mlflow.log_artifact(str(trigger_file), artifact_path='evidently_triggers')
            logger.info('Logged Evidently run (%s) to MLflow run_id=%s.', scenario_tag, run.info.run_id)
        except Exception as exc:
            logger.warning('MLflow logging skipped in Evidently check: %s', exc)
    return full_summary

if __name__ == '__main__':
    shared_engine = load_standalone_rs6_engine()
    normal_out = run_evidently_drift_check(rs_engine=shared_engine, scenario_tag='normal_current_batch')
    print(f"[Normal Batch] Status: {normal_out['gate']['status']} | Message: {normal_out['gate']['user_message']} | Drift Share: {normal_out['gate']['drift_share']:.2f}")
    cur_sample = outputs_to_monitoring_df(shared_engine, DEFAULT_CUR_TIMESTAMPS)
    drifted_sample = make_synthetic_drifted_batch(cur_sample)
    drifted_out = run_evidently_drift_check(rs_engine=shared_engine, cur_df_override=drifted_sample, scenario_tag='simulated_drift_batch')
    print(f"[Drifted Batch] Status: {drifted_out['gate']['status']} | Message: {drifted_out['gate']['user_message']} | Drift Share: {drifted_out['gate']['drift_share']:.2f}")
