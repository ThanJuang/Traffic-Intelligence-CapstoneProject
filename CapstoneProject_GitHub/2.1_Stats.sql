WITH ordered_traffic AS (
    SELECT
        traffic_volume,
        ROW_NUMBER() OVER (ORDER BY traffic_volume) AS rn,
        COUNT(*) OVER () AS total_rows
    FROM Metro_Interstate_Traffic_Volume
    WHERE traffic_volume IS NOT NULL
),
median_val AS (
    SELECT AVG(traffic_volume) AS median_traffic
    FROM ordered_traffic
    WHERE rn IN ((total_rows + 1) / 2, (total_rows + 2) / 2)
),
summary_stats AS (
    SELECT
        COUNT(*) AS n_rows,
        ROUND(AVG(traffic_volume), 2) AS mean_traffic,
        ROUND(AVG(traffic_volume * traffic_volume) - (AVG(traffic_volume) * AVG(traffic_volume)), 2) AS population_variance,
        ROUND(SQRT(MAX(AVG(traffic_volume * traffic_volume) - (AVG(traffic_volume) * AVG(traffic_volume)), 0)), 2) AS population_std_dev,
        MIN(traffic_volume) AS min_traffic,
        MAX(traffic_volume) AS max_traffic,
        MAX(traffic_volume) - MIN(traffic_volume) AS range_traffic
    FROM Metro_Interstate_Traffic_Volume
    WHERE traffic_volume IS NOT NULL
)
SELECT
    s.n_rows,
    s.mean_traffic,
    ROUND(m.median_traffic, 2) AS median_traffic,
    s.population_std_dev,
    s.population_variance,
    s.min_traffic,
    s.max_traffic,
    s.range_traffic
FROM summary_stats s
CROSS JOIN median_val m;