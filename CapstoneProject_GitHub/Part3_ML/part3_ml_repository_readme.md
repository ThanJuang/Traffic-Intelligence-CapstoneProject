# I-94 Corridor ML & Travel Recommendation System (`Part3_ML`)

An end-to-end machine learning, deep learning, and MLOps capstone repository modeling traffic risk, travel duration, traffic regimes, and actionable commuter advisories along the **12-mile Interstate 94 (I-94) westbound corridor between St. Paul and Minneapolis, Minnesota** (MnDOT ATR Station 301, 2012–2018; $n = 48,204$ raw / $48,187$ cleaned hourly records).

The repository progresses systematically from supervised classification and regression (`Task1`), unsupervised clustering and association rule mining (`Task2`), and sequential LSTM forecasting (`Task3`), into a production-ready hybrid Recommendation Service (`Task5_RS`) backed by MLflow tracking, SHAP explainability, Evidently AI 3-tier drift detection, FastAPI serving, and a final capstone report (`Task6_FinalReport`).

---

## System Architecture & End-to-End Flow

At production inference time (`Task5_RS`), user-supplied future timestamps (`YYYY`, `MM`, `DD`, `Hour`) are routed through three specialized predictive engines and synthesized by a supervisory decision and LLM phrasing layer:

1. **Travel-Time Regression Engine (`travel_time_rf_engine.joblib`)**: Random Forest regressor predicting continuous corridor travel duration in minutes (18.0-minute free-flow baseline).
2. **Sequential Weather Forecaster (`model3_weath_168h.keras`)**: 168-hour lookback single-head LSTM outputting probabilities across 11 weather classes.
3. **Sequential Congestion Forecaster (`model3_cong_168h.keras`)**: 168-hour lookback single-head LSTM outputting probabilities across 4 congestion tiers (*Free-Flow*, *Moderate*, *Heavy*, *Severe*).
4. **Supervisory RS Engine (`RS6Engine` / `rs6_service_engine.py`) + LLM Layer (`gemini-3.8-flash`)**: Evaluates a bidirectional 5-hour departure window ($t-1\text{h}$ through $t+3\text{h}$) using a deterministic weighted composite friction score ($0.30 \cdot \text{congestion} + 0.35 \cdot \text{weather} + 0.35 \cdot \text{time}$), enforces extreme-weather `NO_GO` overrides and a $\ge 3.0$-minute strictly faster shift rule, and generates a grounded 1–2 sentence travel advisory (`GO`, `CAUTION`, `DELAY_RECOMMENDED`, or `NO_GO`).
5. **Governance & MLOps Stack**: Tracked via **MLflow** (`mlruns/`), explained locally and globally via **SHAP**, monitored for data/prediction drift via **Evidently AI** (`evidently_reports/`), and exposed via **FastAPI**.

---

## Repository Directory Map ("What Is Where")

```text
Part3_ML/
├── README.md                                      # Repository guide and file inventory
├── Task1_Cls/                                     # Supervised binary accident/high-risk classification
├── Task1_Rgs/                                     # Supervised corridor travel-time regression
├── Task2_KMean_ARMining/                          # Unsupervised K-Means regime clustering & Apriori rule mining
│   ├── AssociationRule/                           # Apriori models (Models 1–5) & interactive rule predictor
│   └── Kmean/                                     # K-Means regime clustering (Models 1–5)
├── Task3_LSTM/                                    # Sequential LSTM modeling & selected Model 3 artifacts
│   └── P3_T3_LSTM/
│       └── model3_rs_engine/                      # Exported Keras LSTM weights, config JSON, & RF joblib engine
├── Task5_RS/                                      # Production RS6 Recommendation Service & MLOps pipeline
│   ├── Dataset/                                   # Raw, cleaned, and 93-feature engineered CSV datasets
│   ├── Engine/                                    # Production model artifacts (.keras, .joblib, .json)
│   ├── evidently_reports/                         # Evidently AI drift JSON summaries & retraining trigger
│   ├── mlruns/                                    # Centralized MLflow SQLite store & experiment artifacts
│   ├── RS_code/                                   # Prototyping & validation Jupyter notebooks (.ipynb)
│   └── RS_Engine_SHAP_Evidently/                  # Production Python modules (.py) for RS6, SHAP, & Evidently
└── Task6_FinalReport/                             # Consolidated final capstone technical report (PDF)
```

---

## Detailed Folder & File Inventory ("What Is What")

### 1. `Task1_Cls/` — Binary High-Risk & Accident Proxy Classification
Constructs a compound weather-visibility high-risk target (`high_risk = 1` using Pairing P7: *Rain/Snow/Storm excluding Drizzle* + *Fog/Mist/Smoke*, capturing 15.69% positive cases) and compares linear vs. tree-based classifiers on chronological, leakage-free splits.

| File | Type | Description |
| :--- | :--- | :--- |
| `AccidentRiskProxy.py` | Python Script | Evaluates 9 Q1/Q2 severe-weather and low-visibility pairings (`P1`–`P9`) to construct and validate the binary `high_risk` proxy target. |
| `accident_risk_proxy_20261201_224447.txt` | Log / Text | Execution log and summary table from the Q1/Q2 accident-risk proxy pairing evaluation. |
| `CapStone_Part3_T1_Cls1.ipynb` / `.py` | Notebook & Script | **Model `p3t1cls1` (Logistic Regression)**: L2-regularized (`C=1.0`, `class_weight='balanced'`) linear baseline achieving **0.9501 Accuracy**, **0.8698 F1**, and **0.9894 ROC-AUC**. |
| `CapStone_Part3_T1_Cls2.ipynb` / `.py` | Notebook & Script | **Model `p3t1cls2` (Random Forest Classifier)**: 300-tree ensemble (`max_depth=15`, `balanced_subsample`) achieving **0.9735 Accuracy**, **0.9267 F1**, and **0.9942 ROC-AUC**. |
| `p3t1_cls1_cls2.txt` | Log / Text | Side-by-side comparison log (`Table cls1v2`) benchmarking `p3t1cls1` vs. `p3t1cls2`. |

---

### 2. `Task1_Rgs/` — Corridor Travel-Time Regression
Models continuous 12-mile I-94 travel duration (`travel_time_min = 18.0 * (1 + a_traffic) * (1 + a_weather)`) anchored to a Google Maps 18.0-minute free-flow baseline, comparing regularized linear regression against Random Forest regression.

| File | Type | Description |
| :--- | :--- | :--- |
| `CapStone_P3_T1_rgs1.ipynb` / `.py` | Notebook & Script | **Model `rgs1` (Ridge Regression)**: Pipeline with median/most-frequent imputation, scaling, one-hot encoding, and `Ridge(alpha=10.0)` (**Test MAE: 3.9864 min**, **$R^2$: 0.5961**). |
| `CapStone_P3_T1_rgs2.ipynb` / `.py` | Notebook & Script | **Model `rgs2` (Random Forest Regressor)**: 200-tree ensemble (`max_depth=14`) capturing non-linear time/weather interactions (**Test MAE: 1.5410 min**, **$R^2$: 0.8603**), plus the interactive `predict_travel_time()` CLI tool. |
| `p3t1_rgs1_rgs2.txt` | Log / Text | Experiment log (`Table rgs1v2`) recording training/test MAE, $R^2$, residual ranges, and worked inference benchmarks. |
| `TravelTimePredictionMachine.png` | Image | Screenshot demonstration of the interactive `predict_travel_time()` CLI output (e.g., Tuesday 08:00 AM Snow $\rightarrow$ 38.94 min via `rgs2`). |
| `P3T1_I94_Corridor_CLS_RGS_Report_PDF.pdf` | Report (PDF) | Combined technical report covering Q1/Q2 proxy justification, `cls1v2` classification, Google Maps baseline calibration, and `rgs1v2` regression. |

---

### 3. `Task2_KMean_ARMining/` — Unsupervised Regime Segmentation & Association Rule Mining
Explores structural traffic patterns across the 48,187 cleaned records using K-Means clustering and Apriori association rule mining.

* **`P3T2.txt`**: Combined execution log for Task 2 clustering and association rule experiments.

#### `Task2_KMean_ARMining/Kmean/`
| File | Type | Description |
| :--- | :--- | :--- |
| `CapStone_P3_T2_KMean.ipynb` / `.py` | Notebook & Script | Evaluates K-Means Models 1–5 across $k \in \{3, 4, 5, 6\}$ using Elbow curves, Silhouette scores, and correlation heatmaps. Selects **Model 3 ($k=4$, without `is_weekend`)** as optimal (**Silhouette: 0.3407**, **Inertia: 77,365.17**), cleanly isolating off-peak, morning/midday, afternoon/evening peak, and high-severity weather regimes. |
| `I94_KMeans_Clustering_Report_PDF.pdf` | Report (PDF) | Full diagnostic report comparing Models 1–5 with cluster scatter plots and within-cluster correlation heatmaps. |

#### `Task2_KMean_ARMining/AssociationRule/`
| File | Type | Description |
| :--- | :--- | :--- |
| `CapStone_P3T2_AssociationRuleMining.ipynb` / `.py` | Notebook & Script | Encodes temporal, day-type, weather, and congestion attributes into boolean matrices (`48,187 x 41`) and mines Apriori rules ($\text{lift} \ge 1.2$, $\text{max\_len} = 4$) across Models 1–5. Powers an interactive menu-driven **Traffic Congestion Prediction Machine** using **Model 5** (0–23h, $\text{conf} \ge 0.70$, 33 rules) as primary predictor with automatic **Model 4** (0–23h, $\text{conf} \ge 0.50$, 61 rules) fallback. |
| `AssociationRuleMining_Report_PDF.pdf` | Report (PDF) | Technical report detailing boolean encoding, grouped vs. hourly granularity, rule metrics, and the Model 5 $\rightarrow$ Model 4 fallback engine. |

---

### 4. `Task3_LSTM/` — Sequential Deep Learning Forecasting (OFAT Study)
Conducts a One-Factor-at-a-Time (OFAT) refinement study across 7 LSTM architectures (`Models 1–7`) after pruning input features from 35 to 27 non-redundant columns.

* **`Task3_LSTM/P3_T3_LSTM/`**:
  * `P3_LSTM_model1-3.ipynb`: Local training and evaluation of **Model 1** (dual-head shared LSTM, 24h), **Model 2** (split single-head LSTMs, 24h), and **Model 3** (split single-head LSTMs with **168-hour** weekly lookback). **Model 3** is selected as the champion architecture (**Congestion Macro F1: 0.9000**, **Accuracy: 89.94%**).
  * `P3_LSTM_model4-7.ipynb`: GPU-accelerated OFAT experiments (**Models 4–7**) testing wider LSTM layers (`128` units), lower learning rate (`5e-4`), lower dropout (`0.10`), and wider dense layers (`64` units) with full MLflow logging.
  * `P3T3_LSTM_Report_PDF.pdf`: Technical report documenting feature pruning (35 $\rightarrow$ 27), OFAT hyperparameter progression, 13-metric evaluation tables, and MLflow run IDs.
* **`Task3_LSTM/P3_T3_LSTM/model3_rs_engine/`** *(Exported Production Model Artifacts)*:
  * `model3_cong_168h.keras`: Trained 168-hour LSTM model predicting 4-tier traffic congestion probabilities.
  * `model3_weath_168h.keras`: Trained 168-hour LSTM model predicting 11-class weather probabilities.
  * `travel_time_rf_engine.joblib`: Serialized Random Forest travel-time regression model (`rgs2`).
  * `model3_engine_config.json`: Engine schema, feature lists, class labels, and lookback configuration metadata.

---

### 5. `Task5_RS/` — Production RS6 Recommendation Service & MLOps Pipeline
Self-contained production workspace housing datasets, model artifacts, prototyping notebooks, modular `.py` services, MLflow tracking logs, and Evidently AI drift reports.

| Subfolder | Stored Contents & Functional Role |
| :--- | :--- |
| **`Dataset/`** | • `Metro_Interstate_Traffic_Volume.csv`: Raw MnDOT I-94 dataset ($48,204 \times 9$).<br>• `Traffic_Volume_Cleaned.csv`: Deduplicated and anomaly-cleaned baseline ($48,187 \times 9$).<br>• `Traffic_Volume_RF93column.csv`: 93-feature engineered tabular dataset ($9,638 \times 93$) used for Random Forest inference and drift reference baselines. |
| **`Engine/`** | Production copy of the 4 core model artifacts (`model3_cong_168h.keras`, `model3_weath_168h.keras`, `travel_time_rf_engine.joblib`, `model3_engine_config.json`). |
| **`RS_code/`** | Interactive Jupyter notebooks for prototyping and validation:<br>• `P3T5_RecommendationSystem.ipynb`: Iterative development from Baseline (`RS_engine_v2`) through `RS Model 5` and standalone `Model RS6`, plus SHAP explainability (`RS6_shap_viz_v2`).<br>• `rs6_evidentlyai.ipynb`: Three-tier drift detection experiments comparing normal vs. simulated drifted batches.<br>• `api_app.ipynb`: FastAPI microservice prototype and endpoint validation. |
| **`RS_Engine_SHAP_Evidently/`** | Clean, modular production Python (`.py`) modules ready for FastAPI and Docker/cloud deployment:<br>• **RS6 Service Engine (`rs6_service_engine.py`)**: `RS6Engine` class orchestrating RF + LSTM inference, bidirectional $t-1\text{h}..t+3\text{h}$ window optimization, `gemini-3.8-flash` phrasing (temperature `0.2`) with deterministic fallback, and 100% numeric faithfulness.<br>• **SHAP Interpretability Module**: Computes global mean $|$SHAP$|$ and per-query local attributions across the 16-feature risk vector (`travel_time_min`, 4 congestion probs, 11 weather probs).<br>• **Evidently AI Monitor (`rs6_evidently_monitor.py`)**: Evaluates incoming batches against reference baselines across Tier 1 (*Normal/Pass*), Tier 2 (*Alert/Investigate*), and Tier 3 (*Drift Detected $\rightarrow$ Retrain*). |
| **`evidently_reports/`** | Structured JSON telemetry outputs (`evidently_summary_normal_current_batch.json`, `evidently_summary_simulated_drift_batch.json`) and automated retraining state file (`retrain_trigger.json`). |
| **`mlruns/`** | Centralized MLflow tracking store containing SQLite backend (`mlflow.db`), numbered experiment directories (`1`–`5`, `7`–`8`), and `RSSystem_mlflow_final` logging parameters, metrics, SHAP plots, and drift artifacts. |

---

### 6. `Task6_FinalReport/` — Capstone Final Report
| File | Type | Description |
| :--- | :--- | :--- |
| `Recommendation_System_Final_Report_PDF.pdf` | Report (PDF) | Comprehensive 26-page capstone report covering project objectives, system architecture, dataset preparation, RS1–RS6 iterative tuning & validation (100% decision concordance, 100% common-sense shift compliance, 100% numeric faithfulness), MLflow logging, SHAP interpretability, Evidently AI 3-tier drift governance, bias/fairness analysis, and compute sustainability. |

---

## Key Validation Highlights

* **Classification (`Task1_Cls`)**: Random Forest (`p3t1cls2`) achieved **97.35% accuracy** and **0.9942 ROC-AUC** on compound weather-visibility high-risk detection.
* **Regression (`Task1_Rgs`)**: Random Forest (`rgs2`) reduced corridor travel-time prediction error to **1.54 min MAE** ($R^2 = 0.8603$) against the 18.0-minute free-flow baseline.
* **Clustering & Rules (`Task2`)**: K-Means (`k=4`, no weekend split) achieved the strongest regime separation (**Silhouette = 0.3407**), while Apriori (`Model 5` + `Model 4` fallback) mined **94 lift-filtered hourly rules** (up to **4.45 lift**).
* **Sequential Forecasting (`Task3_LSTM`)**: Split single-head 168-hour LSTMs (`Model 3`) achieved **0.9000 Macro F1** (89.94% accuracy) on 4-tier congestion forecasting.
* **Production Recommendation Service (`Task5_RS` / `RS6`)**: Achieved **100.0% decision concordance** across `GO`, `CAUTION`, `DELAY_RECOMMENDED`, and `NO_GO` benchmarks, **100.0% common-sense shift compliance** ($\ge 3.0$ min strictly faster departure recommendations, saving 4.81–7.07 min on live peak shifts), and **100.0% numeric faithfulness** with zero LLM hallucinations.