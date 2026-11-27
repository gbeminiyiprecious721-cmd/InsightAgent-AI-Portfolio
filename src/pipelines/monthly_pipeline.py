"""Publish one reconciled Yellow Taxi month as a Parquet and JSON bundle."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb

from src.pipelines.validate_data import (
    INCOMPLETE_FLAGS,
    KPI_FLAGS,
    PICKUP_BUCKETS,
    POLICY_VERSION,
    SUSPICIOUS_FLAGS,
    summarize_validation,
    validated_trips,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = Path("data/processed/yellow_taxi")
PIPELINE_NAME = "yellow_taxi_monthly"
PIPELINE_VERSION = "2.6.0"
PARQUET_NAME = "validated.parquet"
REPORT_NAME = "quality.json"

TIMESTAMP_TYPES = {"TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS"}
INTEGER_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT"}
NUMERIC_TYPES = INTEGER_TYPES | {"FLOAT", "DOUBLE"}
REQUIRED_COLUMNS = {
    "tpep_pickup_datetime": TIMESTAMP_TYPES,
    "tpep_dropoff_datetime": TIMESTAMP_TYPES,
    "passenger_count": INTEGER_TYPES,
    "trip_distance": NUMERIC_TYPES,
    "fare_amount": NUMERIC_TYPES,
    "pulocationid": INTEGER_TYPES,
    "dolocationid": INTEGER_TYPES,
}
QUALITY_FLAGS = ("flag_pickup_outside_window", *INCOMPLETE_FLAGS, *SUSPICIOUS_FLAGS)
CATEGORY_FLAGS = ("is_valid", "is_incomplete", "is_suspicious")
DERIVED_COLUMNS = set(PICKUP_BUCKETS + QUALITY_FLAGS + CATEGORY_FLAGS + KPI_FLAGS)


def reporting_window(month: str) -> tuple[date, date]:
    """Parse an exact YYYY-MM into an inclusive start and exclusive end."""
    error = "Reporting month must be a valid YYYY-MM with a representable next month."
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError(error)
    try:
        start = date.fromisoformat(f"{month}-01")
        end = date(start.year + start.month // 12, start.month % 12 + 1, 1)
    except ValueError as exc:
        raise ValueError(error) from exc
    return start, end


def _check_source_schema(schema: dict[str, str]) -> None:
    by_name = {name.lower(): dtype for name, dtype in schema.items()}
    missing = REQUIRED_COLUMNS.keys() - by_name.keys()
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    for name, allowed_types in REQUIRED_COLUMNS.items():
        if by_name[name] not in allowed_types:
            expected = ", ".join(sorted(allowed_types))
            raise ValueError(
                f"Invalid type for {name}: {by_name[name]}. Expected {expected}."
            )
    collisions = DERIVED_COLUMNS & by_name.keys()
    if collisions:
        raise ValueError(
            f"Source already has validation columns: {', '.join(sorted(collisions))}"
        )


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _build_bundle(
    source: Path, month: str, window: tuple[date, date], staging: Path
) -> None:
    checksum = _sha256(source)
    with duckdb.connect(":memory:") as connection:
        raw = connection.read_parquet(str(source), hive_partitioning=False)
        raw_schema = dict(zip(raw.columns, map(str, raw.types), strict=True))
        _check_source_schema(raw_schema)
        source_rows = raw.aggregate("count(*)").fetchall()[0][0]

        trips = validated_trips(connection, source, *window)
        output_path = staging / PARQUET_NAME
        trips.write_parquet(str(output_path), compression="zstd")
        output = connection.read_parquet(str(output_path), hive_partitioning=False)
        output_schema = dict(zip(output.columns, map(str, output.types), strict=True))
        expected = raw_schema | dict.fromkeys(DERIVED_COLUMNS, "BOOLEAN")
        if (
            output_schema != expected
            or output.columns[: len(raw_schema)] != raw.columns
        ):
            raise ValueError(
                "Output schema does not match source columns and required flags."
            )

        # Summarise the persisted output so the JSON describes the published dataset.
        counts = summarize_validation(output)
    if counts["source_rows"] != source_rows or counts["reconciliation_difference"]:
        raise ValueError(
            "Source rows, output rows, or pickup buckets do not reconcile."
        )
    if _sha256(source) != checksum:
        raise ValueError("Source checksum changed during processing.")

    report = {
        "pipeline": PIPELINE_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "validation_policy_version": POLICY_VERSION,
        "source": {"filename": source.name, "sha256": checksum},
        "reporting_period": {
            "source_month": month,
            "start_inclusive": window[0].isoformat(),
            "end_exclusive": window[1].isoformat(),
        },
        "output": {"filename": PARQUET_NAME, "column_count": len(output_schema)},
        "row_counts": {"source": source_rows, "output": counts["source_rows"]},
        "pickup_buckets": {name: counts[name] for name in PICKUP_BUCKETS},
        "reconciliation_difference": counts["reconciliation_difference"],
        "quality_flags": {name: counts[name] for name in QUALITY_FLAGS},
        "quality_categories": {
            "valid": counts["is_valid"],
            "incomplete": counts["is_incomplete"],
            "suspicious": counts["is_suspicious"],
            # A row can have both categories. The valid count is outside their union.
            "incomplete_and_suspicious": sum(counts[name] for name in CATEGORY_FLAGS)
            - source_rows,
        },
        "kpi_eligibility": {name: counts[name] for name in KPI_FLAGS},
        "execution": {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "duckdb_version": duckdb.__version__,
        },
    }
    (staging / REPORT_NAME).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _require_managed_bundle(path: Path, month: str) -> None:
    """Protect unrelated files and symlinks from replacement."""
    if not path.is_symlink() and path.is_dir():
        files = list(path.iterdir())
        if {file.name for file in files} == {PARQUET_NAME, REPORT_NAME} and all(
            file.is_file() and not file.is_symlink() for file in files
        ):
            try:
                report = json.loads((path / REPORT_NAME).read_text(encoding="utf-8"))
                if (
                    report["pipeline"] == PIPELINE_NAME
                    and report["reporting_period"]["source_month"] == month
                ):
                    return
            except (KeyError, TypeError, ValueError):
                pass
    raise ValueError(f"Refusing to replace or recover an unmanaged directory: {path}")


def process_month(
    source: Path,
    month: str,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    replace: bool = False,
) -> Path:
    """Validate and publish a monthly output bundle, returning its directory."""
    window = reporting_window(month)
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source Parquet file not found: {source}")
    if source.suffix.lower() != ".parquet" or any(
        char in str(source) for char in "*?[]"
    ):
        raise ValueError(
            "Source must be a single .parquet file with no glob characters."
        )
    output_root = output_root.resolve()
    if output_root.is_relative_to((PROJECT_ROOT / "data/raw").resolve()):
        raise ValueError("Output cannot be written under data/raw.")

    target = output_root / f"source_month={month}"
    backup = output_root / f".backup-{month}"
    if any(source.is_relative_to(path.resolve()) for path in (target, backup)):
        raise ValueError("Source cannot be located inside the output or its backup.")
    output_root.mkdir(parents=True, exist_ok=True)

    # Keep one writer per month, including when a process dies and the OS releases the lock.
    with (output_root / f".lock-{month}").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if backup.exists() or backup.is_symlink():
            _require_managed_bundle(backup, month)
            if target.exists() or target.is_symlink():
                _require_managed_bundle(target, month)
                shutil.rmtree(backup)
            else:
                backup.rename(target)

        target_exists = target.exists() or target.is_symlink()
        if target_exists:
            if not replace:
                raise FileExistsError(
                    f"Output already exists: {target}. Use --replace."
                )
            _require_managed_bundle(target, month)

        with tempfile.TemporaryDirectory(
            prefix=f".stage-{month}-", dir=output_root
        ) as directory:
            staging = Path(directory)
            _build_bundle(source, month, window, staging)
            if target_exists:
                target.rename(backup)
            try:
                staging.rename(target)
            except BaseException:
                if target_exists and not target.exists():
                    backup.rename(target)
                raise
            if target_exists:
                shutil.rmtree(backup)
    return target


def main() -> None:
    """Parse CLI options and report expected input or publication errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Input Yellow Taxi Parquet"
    )
    parser.add_argument(
        "--month", required=True, help="Reporting month in YYYY-MM format"
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--replace", action="store_true", help="Replace an existing monthly bundle"
    )
    args = parser.parse_args()
    try:
        target = process_month(
            args.source, args.month, args.output_root, replace=args.replace
        )
    except (ValueError, OSError, duckdb.Error) as exc:
        parser.exit(1, f"Pipeline error: {exc}\n")
    print(f"Validated Parquet: {target / PARQUET_NAME}")
    print(f"Quality report: {target / REPORT_NAME}")


if __name__ == "__main__":
    main()
