SELECT passenger_count, count(*) AS recorded_trips
FROM scoped
WHERE eligible_passenger_count
GROUP BY passenger_count
ORDER BY passenger_count
