SELECT count(*) AS distance_eligible_trips, avg(trip_distance) AS average_positive_miles
FROM scoped
WHERE eligible_trip_distance
