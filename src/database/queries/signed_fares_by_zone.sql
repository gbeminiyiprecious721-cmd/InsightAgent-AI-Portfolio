, ranked AS (
    SELECT pu_location_id, count(*) AS fare_eligible_trips,
           sum(fare_amount) AS signed_fare_total, avg(fare_amount) AS average_recorded_fare
    FROM scoped
    WHERE eligible_fare_analysis
    GROUP BY pu_location_id
    ORDER BY signed_fare_total DESC, pu_location_id NULLS LAST
    LIMIT %(limit)s
)
SELECT r.pu_location_id AS pickup_zone_id, z.zone_name AS pickup_zone_name,
       r.fare_eligible_trips, r.signed_fare_total, r.average_recorded_fare
FROM ranked AS r
LEFT JOIN reporting.zone_lookup AS z ON z.location_id = r.pu_location_id
ORDER BY r.signed_fare_total DESC, r.pu_location_id NULLS LAST
