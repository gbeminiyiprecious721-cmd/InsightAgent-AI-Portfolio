, recorded_tips AS (
    SELECT payment_type,
           CASE WHEN tip_amount NOT IN (
               'NaN'::double precision, 'Infinity'::double precision, '-Infinity'::double precision
           ) THEN tip_amount END AS finite_tip
    FROM scoped
    WHERE eligible_trip_volume
)
SELECT payment_type, count(*) AS recorded_trips, count(finite_tip) AS finite_tip_records,
       sum(finite_tip) AS signed_recorded_tip_total, avg(finite_tip) AS average_recorded_tip,
       count(*) FILTER (WHERE finite_tip > 0) AS positive_tip_records,
       (count(*) FILTER (WHERE finite_tip > 0))::double precision
           / nullif(count(finite_tip), 0) AS positive_tip_share
FROM recorded_tips
GROUP BY payment_type
ORDER BY payment_type NULLS LAST
