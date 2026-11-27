"""Load a verified monthly Yellow Taxi bundle into the dedicated local database."""

import argparse
import hashlib
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import duckdb
import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb

from src.database.batches import register_batch
from src.database.bundle import (
    CSV_COLUMNS,
    DB_COLUMNS,
    DB_SCHEMA,
    SUMMARY_GROUPS,
    CheckedBundle,
    inspect_bundle,
)
from src.database.migrate import MIGRATIONS
from src.pipelines.validate_data import PICKUP_BUCKETS

APPLICATION_DATABASE = "insightagent_ai"
BLOCK_SIZE = 1024 * 1024


def check_database_name(name: str) -> None:
    """Restrict this loader to dedicated InsightAgent application and test databases."""
    if name != APPLICATION_DATABASE and not re.fullmatch(
        r"insightagent_stage(?:33|35)_test_[a-z0-9_]+", name
    ):
        raise ValueError(
            "Use the dedicated insightagent_ai or an approved ingestion test database."
        )


def _check_target(connection: psycopg.Connection) -> None:
    check_database_name(connection.info.dbname)
    address, version = connection.execute(
        "SELECT inet_server_addr(), current_setting('server_version_num')::integer"
    ).fetchone()
    if (address is not None and not address.is_loopback) or version < 180000:
        raise ValueError("The target must be a local PostgreSQL 18 or newer instance.")
    actual = {
        name: (dtype, nullable, precision)
        for name, dtype, nullable, precision in connection.execute("""
            SELECT column_name, data_type, is_nullable, datetime_precision
            FROM information_schema.columns
            WHERE table_schema = 'taxi' AND table_name = 'trip_fact'
            """).fetchall()
    }
    if actual != DB_SCHEMA:
        raise ValueError(
            "Target fact schema is incompatible. Apply the project migrations."
        )
    expected = [
        (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(MIGRATIONS.glob("*.sql"))
    ]
    applied = connection.execute(
        "SELECT filename, sha256 FROM taxi.schema_migration ORDER BY filename"
    ).fetchall()
    if not expected or applied != expected:
        raise ValueError("Target migration ledger differs from the project migrations.")


def _duckdb(work: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "4GB",
            "temp_directory": str(work / "spill"),
        }
    )


def _check_storage(work: Path, bundle: CheckedBundle) -> None:
    # Conservative allowance for the export and temporary comparison work.
    required = max(64 * 1024**2, bundle.batch.row_count * 2048)
    if shutil.disk_usage(work).free < required:
        raise ValueError(
            f"Insufficient local workspace storage; need {required:,} free bytes."
        )


def preflight(
    raw: Path, directory: Path, connection: psycopg.Connection | None = None
) -> CheckedBundle:
    """Check the bundle and, if supplied, the target without writing database rows."""
    if connection is not None:
        _require_idle(connection)
        with connection.transaction():
            connection.execute("SET TRANSACTION READ ONLY")
            _check_target(connection)
    with tempfile.TemporaryDirectory(prefix="insightagent-ingest-") as temp:
        work = Path(temp)
        with _duckdb(work) as engine:
            bundle, _ = inspect_bundle(engine, raw, directory)
            _check_storage(work, bundle)
    return bundle


def _require_idle(connection: psycopg.Connection) -> None:
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError(
            "Use an idle connection so ingestion controls its transaction."
        )


def _copy_to_stage(
    connection: psycopg.Connection,
    engine: duckdb.DuckDBPyConnection,
    rows: duckdb.DuckDBPyRelation,
    path: Path,
    progress: Callable[[str], None],
) -> None:
    # Quote every non-null field so empty text and SQL NULL stay distinguishable.
    fields = ", ".join(f'"{name}"' for name in CSV_COLUMNS)
    rows.project(fields).create_view("ingestion_payload", replace=True)
    engine.execute(
        "COPY ingestion_payload TO ? (FORMAT CSV, HEADER false, FORCE_QUOTE *)",
        [str(path)],
    ).fetchall()
    columns = sql.SQL(", ").join(map(sql.Identifier, DB_COLUMNS))
    connection.execute(
        sql.SQL(
            "CREATE TEMP TABLE trip_stage ON COMMIT DROP AS "
            "SELECT {} FROM taxi.trip_fact WITH NO DATA"
        ).format(columns)
    )
    progress(
        f"Streaming {path.stat().st_size / 1024**2:,.0f} MiB to PostgreSQL staging."
    )
    with (
        path.open("rb") as source,
        connection.cursor().copy(
            sql.SQL("COPY pg_temp.trip_stage ({}) FROM STDIN (FORMAT CSV)").format(
                columns
            )
        ) as copy,
    ):
        for block in iter(lambda: source.read(BLOCK_SIZE), b""):
            copy.write(block)


def _verify_rows(
    connection: psycopg.Connection, bundle: CheckedBundle, batch_id: int | None = None
) -> None:
    groups = bundle.report
    names = tuple(
        name
        for key in ("pickup_buckets", "quality_flags", "kpi_eligibility")
        for name in SUMMARY_GROUPS[key]
    )
    counts = [
        sql.SQL("count(*) FILTER (WHERE {})").format(sql.Identifier(name))
        for name in names
    ]
    relation = (
        sql.SQL("pg_temp.trip_stage")
        if batch_id is None
        else sql.SQL("taxi.trip_fact WHERE batch_id = %s")
    )
    values = connection.execute(
        sql.SQL("""
            SELECT count(*), count(DISTINCT source_row_number),
                   min(source_row_number), max(source_row_number),
                   count(*) FILTER (WHERE is_valid),
                   count(*) FILTER (WHERE is_incomplete),
                   count(*) FILTER (WHERE is_suspicious),
                   count(*) FILTER (WHERE is_incomplete AND is_suspicious),
                   {}
            FROM {}
            """).format(sql.SQL(", ").join(counts), relation),
        () if batch_id is None else (batch_id,),
    ).fetchone()
    size = bundle.batch.row_count
    expected_identity = (size, size, 0 if size else None, size - 1 if size else None)
    if values[:4] != expected_identity:
        raise ValueError("Copied rows or physical source ordinals do not reconcile.")
    if values[4:8] != tuple(
        groups["quality_categories"][k] for k in SUMMARY_GROUPS["quality_categories"]
    ):
        raise ValueError("Database quality categories do not reconcile.")
    actual = dict(zip(names, values[8:], strict=True))
    for key in ("pickup_buckets", "quality_flags", "kpi_eligibility"):
        if {name: actual[name] for name in SUMMARY_GROUPS[key]} != groups[key]:
            raise ValueError(f"Database counts do not reconcile for {key}.")


def _store_quality_report(
    connection: psycopg.Connection, batch_id: int, bundle: CheckedBundle
) -> None:
    windows = bundle.report["pickup_buckets"]
    connection.execute(
        """
        INSERT INTO taxi.batch_quality_report (
            batch_id, before_count, within_count, after_count, unusable_count, source_report
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (batch_id, *(windows[key] for key in PICKUP_BUCKETS), Jsonb(bundle.report)),
    )


def _verify_metadata(
    connection: psycopg.Connection, batch_id: int, bundle: CheckedBundle
) -> None:
    metadata = connection.execute(
        """
        SELECT b.dataset, b.source_month, b.raw_sha256, b.validation_policy_version,
               b.identity_version, b.source_row_count, b.loaded_row_count,
               q.before_count, q.within_count, q.after_count, q.unusable_count, q.source_report
        FROM taxi.ingestion_batch AS b
        JOIN taxi.batch_quality_report AS q USING (batch_id)
        WHERE b.batch_id = %s
        """,
        (batch_id,),
    ).fetchone()
    batch = bundle.batch
    expected = (
        batch.dataset,
        batch.source_month,
        batch.raw_sha256,
        batch.validation_policy_version,
        batch.identity_version,
        batch.row_count,
        batch.row_count,
        *(bundle.report["pickup_buckets"][key] for key in PICKUP_BUCKETS),
    )
    if metadata is None or metadata[:-1] != expected:
        raise ValueError("Persisted batch or quality metadata do not reconcile.")
    for key in (*SUMMARY_GROUPS, "source", "reporting_period", "row_counts"):
        if metadata[-1].get(key) != bundle.report[key]:
            raise ValueError(f"Persisted quality report does not reconcile for {key}.")


def load_month(
    connection: psycopg.Connection,
    raw: Path,
    directory: Path,
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[int, bool]:
    """Load one verified month or prove an unchanged replay is already complete."""
    _require_idle(connection)
    check_database_name(connection.info.dbname)
    with tempfile.TemporaryDirectory(prefix="insightagent-ingest-") as temp:
        work = Path(temp)
        with _duckdb(work) as engine:
            bundle, rows = inspect_bundle(engine, raw, directory)
            _check_storage(work, bundle)
            progress(
                f"Verified {bundle.batch.row_count:,} source records and published payload."
            )
            with connection.transaction():
                connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                connection.execute("SET LOCAL DateStyle TO 'ISO, YMD'")
                _check_target(connection)
                batch_id, created = register_batch(connection, bundle.batch)
                if created:
                    _copy_to_stage(
                        connection, engine, rows, work / "rows.csv", progress
                    )
                    _verify_rows(connection, bundle)
                    progress(
                        "Staging rows and ordinals reconcile. Inserting facts and indexes."
                    )
                    columns = sql.SQL(", ").join(map(sql.Identifier, DB_COLUMNS))
                    connection.execute(
                        sql.SQL(
                            "INSERT INTO taxi.trip_fact (batch_id, {}) "
                            "SELECT %s, {} FROM pg_temp.trip_stage"
                        ).format(columns, columns),
                        (batch_id,),
                    )
                    _store_quality_report(connection, batch_id, bundle)
                _verify_rows(connection, bundle, batch_id)
                _verify_metadata(connection, batch_id, bundle)
                bundle.verify_unchanged()
    return batch_id, created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", required=True, help="Dedicated local PostgreSQL database"
    )
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify inputs and target without loading",
    )
    args = parser.parse_args()
    try:
        check_database_name(args.database)
        with psycopg.connect(dbname=args.database, connect_timeout=3) as connection:
            if args.dry_run:
                checked = preflight(args.raw, args.bundle, connection)
                print(
                    f"Preflight passed for {checked.batch.row_count:,} rows in {args.database}."
                )
            else:
                batch_id, created = load_month(
                    connection,
                    args.raw,
                    args.bundle,
                    progress=lambda message: print(message, flush=True),
                )
                outcome = "Committed" if created else "Verified existing"
                print(f"{outcome} batch {batch_id} in {args.database}.")
    except psycopg.Error as exc:
        parser.exit(
            1,
            f"PostgreSQL ingestion failed ({type(exc).__name__}, SQLSTATE {exc.sqlstate or 'unavailable'}). Check the local connection and target migrations.\n",
        )
    except (ValueError, OSError, duckdb.Error) as exc:
        parser.exit(1, f"Ingestion failed: {str(exc).splitlines()[0]}\n")


if __name__ == "__main__":
    main()
