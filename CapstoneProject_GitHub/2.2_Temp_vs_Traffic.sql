WITH clean_data AS (
    SELECT
        CAST(temp AS REAL) AS x_temp,
        CAST(traffic_volume AS REAL) AS y_traffic
    FROM Metro_Interstate_Traffic_Volume
    WHERE temp IS NOT NULL
      AND traffic_volume IS NOT NULL
      AND temp > 200 -- Excludes invalid/zero Kelvin sensor readings
),
stats AS (
    SELECT
        COUNT(*) AS n,
        AVG(x_temp) AS mean_x,
        AVG(y_traffic) AS mean_y,
        SUM((x_temp - (SELECT AVG(x_temp) FROM clean_data)) *
            (y_traffic - (SELECT AVG(y_traffic) FROM clean_data))) AS cov_num,
        SUM((x_temp - (SELECT AVG(x_temp) FROM clean_data)) *
            (x_temp - (SELECT AVG(x_temp) FROM clean_data))) AS var_x_num,
        SUM((y_traffic - (SELECT AVG(y_traffic) FROM clean_data)) *
            (y_traffic - (SELECT AVG(y_traffic) FROM clean_data))) AS var_y_num
    FROM clean_data
)
SELECT
    n AS valid_rows,
    ROUND(mean_x, 2) AS avg_temp_k,
    ROUND(mean_x - 273.15, 2) AS avg_temp_c,
    ROUND(mean_y, 2) AS avg_traffic_volume,
    ROUND(cov_num / SQRT(var_x_num * var_y_num), 4) AS pearson_r
FROM stats;