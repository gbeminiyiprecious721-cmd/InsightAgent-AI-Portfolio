, ranked AS (
    SELECT pu_location_id, count(*) AS recorded_trips
    FROM scoped
    WHERE eligible_trip_volume
    GROUP BY pu_location_id
    ORDER BY recorded_trips DESC, pu_location_id NULLS LAST
    LIMIT %(limit)s
)
SELECT r.pu_location_id AS pickup_zone_id, z.zone_name AS pickup_zone_name, r.recorded_trips
FROM ranked AS r
LEFT JOIN reporting.zone_lookup AS z ON z.location_id = r.pu_location_id
ORDER BY r.recorded_trips DESC, r.pu_location_id NULLS LAST
