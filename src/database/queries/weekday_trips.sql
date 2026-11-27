SELECT extract(isodow FROM tpep_pickup_datetime)::integer AS iso_weekday,
       count(*) AS recorded_trips
FROM scoped
WHERE eligible_trip_volume
GROUP BY iso_weekday
ORDER BY iso_weekday
