SELECT
    Occupation,
    COUNT(*) AS users,
    ROUND(AVG(Daily_Screen_Time), 2) AS avg_screen_time,
    ROUND(AVG(Sleep_Hours), 2) AS avg_sleep_hours,
    ROUND(AVG(Stress_Level), 2) AS avg_stress,
    ROUND(100.0 * AVG(Burnout), 1) AS burnout_rate_pct
FROM mental_health
GROUP BY Occupation
ORDER BY burnout_rate_pct DESC;

SELECT
    Occupation,
    COUNT(*) AS high_risk_users,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY Occupation),
        1
    ) AS share_within_occupation_pct
FROM mental_health
WHERE Stress_Level > 7 AND Sleep_Hours < 6
GROUP BY Occupation
ORDER BY high_risk_users DESC;

SELECT
    Physical_Activity,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(Burnout), 1) AS burnout_rate_pct,
    ROUND(AVG(Stress_Level), 2) AS avg_stress
FROM mental_health
GROUP BY Physical_Activity
ORDER BY burnout_rate_pct DESC;

SELECT
    Night_Usage,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(Burnout), 1) AS burnout_rate_pct,
    ROUND(AVG(Sleep_Hours), 2) AS avg_sleep_hours
FROM mental_health
GROUP BY Night_Usage;

SELECT
    Person_ID,
    Occupation,
    Age,
    Stress_Level,
    Sleep_Hours,
    Daily_Screen_Time,
    Burnout,
    Depression,
    Anxiety
FROM mental_health
WHERE Stress_Level > 7 AND Sleep_Hours < 6
ORDER BY Stress_Level DESC, Sleep_Hours ASC
LIMIT 10;
