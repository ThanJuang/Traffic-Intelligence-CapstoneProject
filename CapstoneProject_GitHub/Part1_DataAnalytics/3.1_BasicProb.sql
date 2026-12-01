WITH base_rows AS (
    SELECT
        CAST(traffic_volume AS REAL) AS traffic_volume,
        TRIM(weather_main) AS weather_main
    FROM Metro_Interstate_Traffic_Volume
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
)
SELECT
    COUNT(*) AS total_rows,
    SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END) AS congestion_rows,
    SUM(CASE WHEN LOWER(weather_main) = 'clear' THEN 1 ELSE 0 END) AS clear_weather_rows,
    SUM(CASE WHEN traffic_volume > 5500 AND LOWER(weather_main) = 'clear' THEN 1 ELSE 0 END) AS congestion_and_clear_rows,
    ROUND(AVG(CASE WHEN traffic_volume > 5500 THEN 1.0 ELSE 0.0 END), 4) AS p_congestion,
    ROUND(AVG(CASE WHEN LOWER(weather_main) = 'clear' THEN 1.0 ELSE 0.0 END), 4) AS p_clear_weather,
    ROUND(AVG(CASE WHEN traffic_volume > 5500 AND LOWER(weather_main) = 'clear' THEN 1.0 ELSE 0.0 END), 4) AS p_congestion_and_clear
FROM base_rows;