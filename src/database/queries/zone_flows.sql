, ranked AS (
    SELECT pu_location_id, do_location_id, count(*) AS recorded_trips
    FROM scoped
    WHERE eligible_trip_volume
    GROUP BY pu_location_id, do_location_id
    ORDER BY recorded_trips DESC, pu_location_id NULLS LAST, do_location_id NULLS LAST
    LIMIT %(limit)s
)
SELECT r.pu_location_id AS pickup_zone_id, pu.zone_name AS pickup_zone_name,
       r.do_location_id AS dropoff_zone_id, dz.zone_name AS dropoff_zone_name,
       r.recorded_trips
FROM ranked AS r
LEFT JOIN reporting.zone_lookup AS pu ON pu.location_id = r.pu_location_id
LEFT JOIN reporting.zone_lookup AS dz ON dz.location_id = r.do_location_id
ORDER BY r.recorded_trips DESC, r.pu_location_id NULLS LAST, r.do_location_id NULLS LAST
