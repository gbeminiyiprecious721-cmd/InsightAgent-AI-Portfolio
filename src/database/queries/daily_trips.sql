SELECT tpep_pickup_datetime::date AS pickup_date, count(*) AS recorded_trips
FROM scoped
WHERE eligible_trip_volume
GROUP BY pickup_date
ORDER BY pickup_date
