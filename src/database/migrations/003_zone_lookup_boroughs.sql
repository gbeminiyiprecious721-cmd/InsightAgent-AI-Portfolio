-- Publish the official public TLC borough and service-zone labels for geographic reporting.
-- CREATE OR REPLACE keeps the view owner and its existing SELECT grants. The two
-- original columns stay first and unchanged; the new columns are appended.
CREATE OR REPLACE VIEW reporting.zone_lookup AS
SELECT location_id, zone_name, borough, service_zone
FROM taxi.taxi_zone;

REVOKE ALL ON reporting.zone_lookup FROM PUBLIC;
