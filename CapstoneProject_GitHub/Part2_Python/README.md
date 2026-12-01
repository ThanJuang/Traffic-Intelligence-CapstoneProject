\# Capstone Project Part 2 — Traffic Volume Pipeline (`Part2\_Python`)



\## Overview

This folder contains the Python pipeline scripts, consolidated logging output, visualization artifact, and PDF summary for Module 33 Capstone Project Part 2 (traffic volume data cleaning, feature engineering and analysis, visualization, and query mini-app).



\## Folder Contents

\- `M33\_FeatureEngineering.py` — Feature engineering pipeline for the traffic dataset.

\- `M33\_Visualisation.py` — Visualisation and analysis script, generating `report\_4panel\_C4TW\_C4TH\_WDWE\_TVHD.png`.

\- `M33\_MiniApp.py` — Interactive query mini-app for traffic history, condition prediction, weather history, and hourly volume queries.

\- `pipeline.py` — Initial CSV loading and logging setup helper script.

\- `pipeline` (`pipeline.log`) — Consolidated log file capturing `INFO`, `WARNING`, and `ERROR` entries across pipeline steps without raw tracebacks.

\- `logs/` — Directory used during pipeline log runs.

\- `report\_4panel\_C4TW\_C4TH\_WDWE\_TVHD.png` — 4-panel visualisation figure.

\- `Traffic\_Pipeline\_Visualisation\_and\_MiniA...pdf` — Compiled PDF document of visualisation and mini-app outputs.



\## Logging \& Execution Notes

\- Logs are formatted as `timestamp | level | logger\_name | message` and appended to `pipeline.log` (`mode="a"`).

\- Run scripts in pipeline order (`M33\_FeatureEngineering.py` → `M33\_Visualisation.py` / `M33\_MiniApp.py`) from the project root so relative data and log paths resolve cleanly.

