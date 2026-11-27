, ranked AS (
    -- Same counts as zone_flows, optionally restricted to pickups in one official borough.
    SELECT s.pu_location_id, s.do_location_id, count(*) AS recorded_trips
    FROM scoped AS s
    WHERE s.eligible_trip_volume
      AND (
          %(pickup_borough)s::text IS NULL
          OR s.pu_location_id IN (
              SELECT location_id FROM reporting.zone_lookup
              WHERE borough = %(pickup_borough)s::text
          )
      )
    GROUP BY s.pu_location_id, s.do_location_id
    ORDER BY recorded_trips DESC, s.pu_location_id NULLS LAST, s.do_location_id NULLS LAST
    LIMIT %(limit)s
)
SELECT r.pu_location_id AS pickup_zone_id, pu.zone_name AS pickup_zone_name,
       pu.borough AS pickup_borough,
       r.do_location_id AS dropoff_zone_id, dz.zone_name AS dropoff_zone_name,
       dz.borough AS dropoff_borough,
       r.recorded_trips
FROM ranked AS r
LEFT JOIN reporting.zone_lookup AS pu ON pu.location_id = r.pu_location_id
LEFT JOIN reporting.zone_lookup AS dz ON dz.location_id = r.do_location_id
ORDER BY r.recorded_trips DESC, r.pu_location_id NULLS LAST, r.do_location_id NULLS LAST
