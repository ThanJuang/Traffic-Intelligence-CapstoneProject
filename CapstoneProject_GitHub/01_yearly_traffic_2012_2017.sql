WITH yearly AS (
    SELECT
        CAST(SUBSTR(date_time, 1, 4) AS INTEGER) AS year,
        COUNT(*) AS row_count,
        SUM(traffic_volume) AS total_traffic
    FROM Metro_Interstate_Traffic_Volume
    WHERE CAST(SUBSTR(date_time, 1, 4) AS INTEGER) BETWEEN 2012 AND 2017
    GROUP BY year
)
SELECT
    year,
    row_count,
    total_traffic,
    total_traffic - LAG(total_traffic) OVER (ORDER BY year) AS abs_change,
    ROUND(
        (total_traffic - LAG(total_traffic) OVER (ORDER BY year)) * 100.0
        / LAG(total_traffic) OVER (ORDER BY year),
        2
    ) AS pct_change,
    CASE
        WHEN LAG(total_traffic) OVER (ORDER BY year) IS NULL THEN 'Baseline'
        WHEN total_traffic > LAG(total_traffic) OVER (ORDER BY year) THEN 'Increase'
        WHEN total_traffic < LAG(total_traffic) OVER (ORDER BY year) THEN 'Decrease'
        ELSE 'No Change'
    END AS trend
FROM yearly
ORDER BY year;