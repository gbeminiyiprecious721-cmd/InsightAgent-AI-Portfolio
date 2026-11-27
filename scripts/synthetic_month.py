"""Generate a small synthetic taxi month for the isolated dashboard."""

from pathlib import Path

import duckdb

from src.pipelines.monthly_pipeline import process_month


def make_bundle(root: Path, fare: int = -5) -> tuple[Path, Path]:
    root.mkdir()
    raw = root / "synthetic_stage33.parquet"
    with duckdb.connect() as con:
        con.sql(
            """
            SELECT 1::INTEGER AS VendorID, pickup::TIMESTAMP AS tpep_pickup_datetime,
                   dropoff::TIMESTAMP AS tpep_dropoff_datetime, passengers::BIGINT AS passenger_count,
                   miles::DOUBLE AS trip_distance, 1::BIGINT AS RatecodeID,
                   store_flag AS store_and_fwd_flag, pu::INTEGER AS PULocationID,
                   2::INTEGER AS DOLocationID, 1::BIGINT AS payment_type, fare::DOUBLE AS fare_amount,
                   0.5::DOUBLE AS extra, 0.5::DOUBLE AS mta_tax, 0::DOUBLE AS tip_amount,
                   0::DOUBLE AS tolls_amount, 0::DOUBLE AS improvement_surcharge,
                   fare::DOUBLE AS total_amount, 0::DOUBLE AS congestion_surcharge,
                   NULL::DOUBLE AS Airport_fee, 0::DOUBLE AS cbd_congestion_fee
            FROM (VALUES
                ('2025-01-31 23:59:59.999999', '2025-02-01', 1, 0, ?, '', 1),
                ('2025-01-31 23:59:59.999999', '2025-02-01', 1, 0, ?, '', 1),
                ('2024-12-31', NULL, NULL, NULL, NULL, NULL, NULL),
                ('2025-01-02', 'infinity', 2, 'Infinity'::DOUBLE, 'NaN'::DOUBLE, 'a,"b"', 9999)
            ) AS v(pickup, dropoff, passengers, miles, fare, store_flag, pu)
            """,
            params=[fare, fare],
        ).write_parquet(str(raw))
    return raw, process_month(raw, "2025-01", root / "processed")
