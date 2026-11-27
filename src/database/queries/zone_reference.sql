-- Official zone labels. The shared scope above is not referenced, so no trip rows are read.
SELECT location_id, zone_name, borough, service_zone
FROM reporting.zone_lookup
ORDER BY location_id
LIMIT %(limit)s
