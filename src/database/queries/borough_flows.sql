, paired AS (
    -- Missing and unmatched zone IDs keep a NULL borough and stay in the matrix.
    SELECT pu.borough AS pickup_borough, dz.borough AS dropoff_borough, count(*) AS recorded_trips
    FROM scoped AS s
    LEFT JOIN reporting.zone_lookup AS pu ON pu.location_id = s.pu_location_id
    LEFT JOIN reporting.zone_lookup AS dz ON dz.location_id = s.do_location_id
    WHERE s.eligible_trip_volume
    GROUP BY pu.borough, dz.borough
)
SELECT pickup_borough, dropoff_borough, recorded_trips
FROM paired
ORDER BY recorded_trips DESC, pickup_borough NULLS LAST, dropoff_borough NULLS LAST
LIMIT %(limit)s
