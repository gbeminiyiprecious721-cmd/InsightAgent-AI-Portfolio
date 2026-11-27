"""Apply ordered SQL migrations and verify the recorded migration history."""

import argparse
import hashlib
import re
from pathlib import Path

import psycopg
from psycopg.pq import TransactionStatus

MIGRATIONS = Path(__file__).with_name("migrations")


def apply_migrations(
    connection: psycopg.Connection, directory: Path = MIGRATIONS
) -> list[str]:
    """Apply all pending migrations atomically and return their filenames."""
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError(
            "Use an idle connection so migration results commit independently."
        )

    files = sorted(directory.glob("*.sql"))
    versions = [path.name.split("_", 1)[0] for path in files]
    if (
        not files
        or any(not re.fullmatch(r"[0-9]{3}_[a-z0-9_]+\.sql", p.name) for p in files)
        or len(set(versions)) != len(versions)
    ):
        raise ValueError("Expected uniquely numbered NNN_name.sql migration files.")

    contents = [(path.name, path.read_bytes()) for path in files]
    expected = [(name, hashlib.sha256(body).hexdigest()) for name, body in contents]
    with connection.transaction():
        connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        connection.execute("SET LOCAL search_path = pg_catalog")
        # Serialize migration runners in this database before reading the ledger.
        connection.execute("SELECT pg_advisory_xact_lock(918211, 32)")
        connection.execute("CREATE SCHEMA IF NOT EXISTS taxi")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS taxi.schema_migration (
                filename text PRIMARY KEY,
                sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
                applied_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """)
        applied = connection.execute(
            "SELECT filename, sha256 FROM taxi.schema_migration ORDER BY filename"
        ).fetchall()
        if applied != expected[: len(applied)]:
            raise ValueError("Migration history differs from the versioned SQL files.")

        for (name, body), (_, digest) in zip(
            contents[len(applied) :], expected[len(applied) :], strict=True
        ):
            connection.execute(body.decode("utf-8"))
            connection.execute(
                "INSERT INTO taxi.schema_migration (filename, sha256) VALUES (%s, %s)",
                (name, digest),
            )
    return [name for name, _ in expected[len(applied) :]]


def main() -> None:
    """Migrate the explicitly selected PostgreSQL database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Target database name")
    args = parser.parse_args()
    try:
        # Set host and user with libpq environment variables. Keep passwords out of logs.
        with psycopg.connect(dbname=args.database, connect_timeout=3) as connection:
            applied = apply_migrations(connection)
    except (psycopg.Error, OSError, ValueError) as exc:
        parser.exit(
            1, f"Migration failed ({type(exc).__name__}): {str(exc).splitlines()[0]}\n"
        )
    print(f"Applied: {', '.join(applied)}" if applied else "No pending migrations.")


if __name__ == "__main__":
    main()
