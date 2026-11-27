SELECT extract(hour FROM tpep_pickup_datetime)::integer AS pickup_hour,
       count(*) AS recorded_trips
FROM scoped
WHERE eligible_trip_volume
GROUP BY pickup_hour
ORDER BY pickup_hour
