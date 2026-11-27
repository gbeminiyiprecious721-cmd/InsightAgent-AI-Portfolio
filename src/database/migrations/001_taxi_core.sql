-- The migration runner creates the taxi schema and its ledger in this transaction.
CREATE SCHEMA reporting;
REVOKE ALL ON SCHEMA taxi, reporting FROM PUBLIC;

CREATE TABLE taxi.ingestion_batch (
    batch_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset text NOT NULL,
    source_month date NOT NULL,
    source_filename text NOT NULL,
    raw_sha256 text NOT NULL CHECK (raw_sha256 ~ '^[0-9a-f]{64}$'),
    validated_sha256 text NOT NULL CHECK (validated_sha256 ~ '^[0-9a-f]{64}$'),
    quality_report_sha256 text NOT NULL CHECK (quality_report_sha256 ~ '^[0-9a-f]{64}$'),
    validation_policy_version text NOT NULL,
    pipeline_version text NOT NULL,
    identity_version text NOT NULL,
    source_row_count bigint NOT NULL CHECK (source_row_count >= 0),
    loaded_row_count bigint NOT NULL,
    loaded_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT ingestion_batch_month_start CHECK (
        isfinite(source_month) AND extract(day FROM source_month) = 1
    ),
    CONSTRAINT ingestion_batch_rows_reconciled CHECK (loaded_row_count = source_row_count),
    CONSTRAINT ingestion_batch_month_unique UNIQUE (dataset, source_month),
    CONSTRAINT ingestion_batch_raw_unique UNIQUE (dataset, raw_sha256)
);

CREATE TABLE taxi.taxi_zone (
    location_id integer PRIMARY KEY,
    borough text,
    zone_name text,
    service_zone text,
    lookup_sha256 text NOT NULL CHECK (lookup_sha256 ~ '^[0-9a-f]{64}$')
);

CREATE TABLE taxi.trip_fact (
    batch_id bigint NOT NULL REFERENCES taxi.ingestion_batch (batch_id),
    source_row_number bigint NOT NULL CHECK (source_row_number >= 0),

    -- Keep the TLC types and nulls. Recorded zone IDs can be absent or unmatched.
    vendor_id integer,
    tpep_pickup_datetime timestamp(6) without time zone,
    tpep_dropoff_datetime timestamp(6) without time zone,
    passenger_count bigint,
    trip_distance double precision,
    rate_code_id bigint,
    store_and_fwd_flag text,
    pu_location_id integer,
    do_location_id integer,
    payment_type bigint,
    fare_amount double precision,
    extra double precision,
    mta_tax double precision,
    tip_amount double precision,
    tolls_amount double precision,
    improvement_surcharge double precision,
    total_amount double precision,
    congestion_surcharge double precision,
    airport_fee double precision,
    cbd_congestion_fee double precision,

    -- Persist the Stage 2.5 outputs without duplicating its business rules in SQL.
    before_reporting_window boolean NOT NULL,
    within_reporting_window boolean NOT NULL,
    after_reporting_window boolean NOT NULL,
    flag_missing_pickup boolean NOT NULL,
    flag_missing_dropoff boolean NOT NULL,
    flag_nonfinite_pickup boolean NOT NULL,
    flag_nonfinite_dropoff boolean NOT NULL,
    flag_dropoff_before_pickup boolean NOT NULL,
    flag_zero_duration boolean NOT NULL,
    flag_missing_passenger_count boolean NOT NULL,
    flag_nonpositive_passenger_count boolean NOT NULL,
    flag_missing_trip_distance boolean NOT NULL,
    flag_nonfinite_trip_distance boolean NOT NULL,
    flag_nonpositive_trip_distance boolean NOT NULL,
    flag_missing_fare_amount boolean NOT NULL,
    flag_nonfinite_fare_amount boolean NOT NULL,
    flag_negative_fare boolean NOT NULL,
    flag_missing_pickup_location boolean NOT NULL,
    flag_missing_dropoff_location boolean NOT NULL,
    flag_pickup_outside_window boolean NOT NULL,
    unusable_pickup_for_window boolean NOT NULL,
    is_incomplete boolean NOT NULL,
    is_suspicious boolean NOT NULL,
    is_valid boolean NOT NULL,
    eligible_trip_volume boolean NOT NULL,
    eligible_fare_analysis boolean NOT NULL,
    eligible_passenger_count boolean NOT NULL,
    eligible_trip_duration boolean NOT NULL,
    eligible_trip_distance boolean NOT NULL,

    PRIMARY KEY (batch_id, source_row_number)
);

CREATE INDEX trip_fact_pickup_time_idx ON taxi.trip_fact (tpep_pickup_datetime);
CREATE INDEX trip_fact_pickup_zone_time_idx
    ON taxi.trip_fact (pu_location_id, tpep_pickup_datetime);

CREATE TABLE taxi.batch_quality_report (
    batch_id bigint PRIMARY KEY REFERENCES taxi.ingestion_batch (batch_id),
    before_count bigint NOT NULL CHECK (before_count >= 0),
    within_count bigint NOT NULL CHECK (within_count >= 0),
    after_count bigint NOT NULL CHECK (after_count >= 0),
    unusable_count bigint NOT NULL CHECK (unusable_count >= 0),
    source_report jsonb NOT NULL CHECK (jsonb_typeof(source_report) = 'object'),
    reconciled_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
