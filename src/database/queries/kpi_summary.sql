SELECT count(*) FILTER (WHERE eligible_trip_volume) AS recorded_trips,
       count(*) FILTER (WHERE eligible_fare_analysis) AS fare_eligible_trips,
       sum(fare_amount) FILTER (WHERE eligible_fare_analysis) AS signed_fare_total,
       avg(fare_amount) FILTER (WHERE eligible_fare_analysis) AS average_recorded_fare,
       count(*) FILTER (WHERE eligible_passenger_count) AS passenger_eligible_trips,
       avg(passenger_count::double precision) FILTER (WHERE eligible_passenger_count)
           AS average_passenger_count,
       count(*) FILTER (WHERE eligible_trip_distance) AS distance_eligible_trips,
       avg(trip_distance) FILTER (WHERE eligible_trip_distance) AS average_positive_miles,
       count(*) FILTER (WHERE eligible_trip_duration) AS duration_eligible_trips,
       avg(extract(epoch FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60)
           FILTER (WHERE eligible_trip_duration)::double precision AS average_valid_minutes
FROM scoped
