SELECT count(*) AS duration_eligible_trips,
       avg(extract(epoch FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60)
           ::double precision AS average_valid_minutes
FROM scoped
WHERE eligible_trip_duration
