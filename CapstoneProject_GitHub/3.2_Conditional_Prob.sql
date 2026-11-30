WITH base AS (
    SELECT
        CAST(traffic_volume AS REAL) AS traffic_volume,
        CAST(temp AS REAL) AS temp_k,
        LOWER(TRIM(weather_main)) AS weather_clean
    FROM Metro_Interstate_Traffic_Volume
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
      AND temp IS NOT NULL
      AND temp > 200
),
flags AS (
    SELECT
        CASE WHEN traffic_volume > 5500 THEN 1.0 ELSE 0.0 END AS is_cong,
        CASE WHEN weather_clean = 'clear' THEN 1.0 ELSE 0.0 END AS is_clear,
        CASE WHEN weather_clean = 'clouds' THEN 1.0 ELSE 0.0 END AS is_cloudy,
        CASE WHEN temp_k > 292.0 THEN 1.0 ELSE 0.0 END AS is_high_temp
    FROM base
),
probs AS (
    SELECT
        AVG(is_cong) AS p_cong,
        AVG(is_clear) AS p_clear,
        AVG(is_high_temp) AS p_high_temp,
        AVG(CASE WHEN is_cong = 1.0 AND is_clear = 1.0 THEN 1.0 ELSE 0.0 END) AS p_cong_and_clear,
        AVG(CASE WHEN is_cong = 1.0 AND is_high_temp = 1.0 THEN 1.0 ELSE 0.0 END) AS p_cong_and_high_temp,
        SUM(CASE WHEN is_clear = 1.0 AND is_cong = 1.0 THEN 1.0 ELSE 0.0 END) AS clear_cong,
        SUM(CASE WHEN is_clear = 1.0 AND is_cong = 0.0 THEN 1.0 ELSE 0.0 END) AS clear_no_cong,
        SUM(CASE WHEN is_cloudy = 1.0 AND is_cong = 1.0 THEN 1.0 ELSE 0.0 END) AS cloudy_cong,
        SUM(CASE WHEN is_cloudy = 1.0 AND is_cong = 0.0 THEN 1.0 ELSE 0.0 END) AS cloudy_no_cong
    FROM flags
)
SELECT 'P(Clear Weather | Congestion)' AS metric,
       CAST(ROUND(p_cong_and_clear / NULLIF(p_cong, 0.0), 4) AS TEXT) AS value
FROM probs
UNION ALL
SELECT 'P(High Temp > 292K | Congestion)',
       CAST(ROUND(p_cong_and_high_temp / NULLIF(p_cong, 0.0), 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'P(Clear AND Congestion)',
       CAST(ROUND(p_cong_and_clear, 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'P(Clear) * P(Congestion)',
       CAST(ROUND(p_clear * p_cong, 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'Abs Diff |P(A∩B) - P(A)P(B)|',
       CAST(ROUND(ABS(p_cong_and_clear - (p_clear * p_cong)), 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'Independence (Clear vs Cong)',
       CASE
           WHEN ABS(p_cong_and_clear - (p_clear * p_cong)) < 0.005
               THEN 'Approximately Independent'
           ELSE 'Not Independent'
       END
FROM probs
UNION ALL
SELECT 'Odds Congestion (Clear)',
       CAST(ROUND(clear_cong / NULLIF(clear_no_cong, 0.0), 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'Odds Congestion (Cloudy)',
       CAST(ROUND(cloudy_cong / NULLIF(cloudy_no_cong, 0.0), 4) AS TEXT)
FROM probs
UNION ALL
SELECT 'Odds Ratio (Clear vs Cloudy)',
       CAST(ROUND(
           (clear_cong / NULLIF(clear_no_cong, 0.0)) /
           NULLIF((cloudy_cong / NULLIF(cloudy_no_cong, 0.0)), 0.0),
           4
       ) AS TEXT)
FROM probs;