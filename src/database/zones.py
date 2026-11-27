"""Validate and install a complete NYC TLC taxi-zone lookup snapshot."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import psycopg

from src.database.security import project_roles

HEADERS = ("LocationID", "Borough", "Zone", "service_zone")
OFFICIAL_ZONE_COUNT = 265
OFFICIAL_ZONE_SHA256 = (
    "1a99e105092230f8620f301edcca7f80d3080642ff404d28ed957d3fa222c8ed"
)


def read_lookup(
    path: Path, expected_count: int = OFFICIAL_ZONE_COUNT
) -> tuple[str, list[tuple[int, str, str, str]]]:
    """Return the source digest and unchanged text from a valid lookup CSV."""
    data = path.read_bytes()
    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
    )
    if tuple(reader.fieldnames or ()) != HEADERS:
        raise ValueError("Unexpected TLC taxi-zone CSV headers.")
    rows = {}
    for row in reader:
        if None in row or any(not row[key] or not row[key].strip() for key in HEADERS):
            raise ValueError(
                f"Missing or extra zone fields on CSV line {reader.line_num}."
            )
        try:
            location = int(row["LocationID"])
        except ValueError as exc:
            raise ValueError(
                f"Invalid LocationID on CSV line {reader.line_num}."
            ) from exc
        if location <= 0 or location in rows:
            raise ValueError(
                f"Duplicate or nonpositive LocationID on CSV line {reader.line_num}."
            )
        rows[location] = (location, row["Borough"], row["Zone"], row["service_zone"])
    if set(rows) != set(range(1, expected_count + 1)):
        raise ValueError(
            f"Expected the approved complete lookup with IDs 1–{expected_count}."
        )
    return hashlib.sha256(data).hexdigest(), [rows[key] for key in sorted(rows)]


def load_lookup(
    connection: psycopg.Connection,
    path: Path,
    expected_count: int = OFFICIAL_ZONE_COUNT,
    *,
    expected_sha256: str | None = None,
) -> tuple[int, bool]:
    """Install a complete snapshot once, or verify the existing identical snapshot."""
    project_roles(connection.info.dbname)
    if connection.info.host and not connection.info.host.startswith("/"):
        raise ValueError("Load the lookup through a local Unix socket.")
    digest, rows = read_lookup(path, expected_count)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("CSV checksum differs from the approved TLC snapshot.")
    expected = [(*row, digest) for row in rows]
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(918211, 36)")
        existing = connection.execute("""
            SELECT location_id, borough, zone_name, service_zone, lookup_sha256
            FROM taxi.taxi_zone ORDER BY location_id
        """).fetchall()
        if existing:
            if existing != expected:
                raise ValueError(
                    "Installed taxi-zone lookup differs. A reviewed refresh is required."
                )
            return len(rows), False
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO taxi.taxi_zone (location_id, borough, zone_name, service_zone, lookup_sha256)
                VALUES (%s, %s, %s, %s, %s)
            """,
                expected,
            )
    return len(rows), True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    try:
        project_roles(args.database)
        with psycopg.connect(dbname=args.database, connect_timeout=3) as connection:
            count, created = load_lookup(
                connection, args.csv, expected_sha256=OFFICIAL_ZONE_SHA256
            )
    except psycopg.Error as exc:
        parser.exit(
            1,
            f"Zone load failed ({type(exc).__name__}). Check local credentials and grants.\n",
        )
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Zone load failed: {exc}\n")
    print(f"{'Loaded' if created else 'Verified existing'} {count} taxi zones.")


if __name__ == "__main__":
    main()
