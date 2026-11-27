-- Publish only the columns needed by the approved analytical queries.
CREATE VIEW reporting.trip_metrics AS
SELECT b.source_month,
       f.tpep_pickup_datetime, f.tpep_dropoff_datetime,
       f.pu_location_id, f.do_location_id, f.payment_type,
       f.fare_amount, f.tip_amount, f.passenger_count, f.trip_distance,
       f.eligible_trip_volume, f.eligible_fare_analysis, f.eligible_passenger_count,
       f.eligible_trip_distance, f.eligible_trip_duration
FROM taxi.trip_fact AS f
JOIN taxi.ingestion_batch AS b USING (batch_id)
WHERE b.dataset = 'yellow_taxi';

CREATE VIEW reporting.zone_lookup AS
SELECT location_id, zone_name
FROM taxi.taxi_zone;

REVOKE ALL ON reporting.trip_metrics, reporting.zone_lookup FROM PUBLIC;
