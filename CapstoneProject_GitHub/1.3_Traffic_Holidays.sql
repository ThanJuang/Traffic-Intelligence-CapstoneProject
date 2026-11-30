WITH tagged_holidays AS (
    SELECT
        CAST(SUBSTR(date_time, 1, 4) AS INTEGER) AS year,
        SUBSTR(date_time, 1, 10) AS date_str,
        temp AS temp_k,
        ROUND(temp - 273.15, 2) AS temp_c,
        ROUND(((temp - 273.15) * 9.0 / 5.0) + 32, 2) AS temp_f,
        traffic_volume,
        CASE
            WHEN holiday LIKE '%New Year%' OR SUBSTR(date_time, 6, 5) = '01-01'
                THEN 'New Year''s Day'
            WHEN holiday LIKE '%Labor%'
              OR SUBSTR(date_time, 1, 10) IN ('2015-09-07', '2016-09-05', '2017-09-04')
                THEN 'Labor Day'
        END AS holiday_group
    FROM Metro_Interstate_Traffic_Volume
    WHERE CAST(SUBSTR(date_time, 1, 4) AS INTEGER) IN (2015, 2016, 2017)
      AND temp > 200
)
SELECT
    holiday_group,
    year,
    COUNT(*) AS hourly_rows,
    ROUND(MIN(temp_c), 2) AS min_c,
    ROUND(AVG(temp_c), 2) AS avg_c,
    ROUND(MAX(temp_c), 2) AS max_c,
    ROUND(MIN(temp_f), 2) AS min_f,
    ROUND(AVG(temp_f), 2) AS avg_f,
    ROUND(MAX(temp_f), 2) AS max_f,
    ROUND(AVG(traffic_volume), 0) AS avg_traffic
FROM tagged_holidays
WHERE holiday_group IS NOT NULL
GROUP BY holiday_group, year
ORDER BY holiday_group, year;