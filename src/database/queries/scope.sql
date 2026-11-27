-- Source month chooses the batch; the pickup interval chooses recorded event times.
WITH scoped AS (
    SELECT f.*
    FROM reporting.trip_metrics AS f
    WHERE f.source_month = %(source_month)s
      AND f.tpep_pickup_datetime >= %(start)s
      AND f.tpep_pickup_datetime < %(end)s
      AND (%(pickup_zone)s::integer IS NULL OR f.pu_location_id = %(pickup_zone)s::integer)
)
