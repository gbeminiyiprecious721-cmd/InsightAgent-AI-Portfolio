-- Live counts for every row in one source batch, independent of the persisted report.
-- The pickup-interval scope above is deliberately not used: it would exclude out-of-month,
-- null and non-finite pickups, which still belong to the source file.
SELECT count(*) AS source_records,
       count(*) FILTER (WHERE eligible_trip_volume) AS eligible_trip_volume,
       count(*) FILTER (WHERE eligible_fare_analysis) AS eligible_fare_analysis,
       count(*) FILTER (WHERE eligible_passenger_count) AS eligible_passenger_count,
       count(*) FILTER (WHERE eligible_trip_duration) AS eligible_trip_duration,
       count(*) FILTER (WHERE eligible_trip_distance) AS eligible_trip_distance
FROM reporting.trip_metrics
WHERE source_month = %(source_month)s
