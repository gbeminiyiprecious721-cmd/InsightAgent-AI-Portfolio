"""Provision least-privilege roles and render scoped Unix-socket authentication."""

import argparse
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql


@dataclass(frozen=True)
class Roles:
    owner: str
    loader: str
    reader: str


def project_roles(database: str) -> Roles:
    """Select application roles or names scoped to a Stage 3.5 test database."""
    if database == "insightagent_ai":
        stem = "insightagent"
    elif re.fullmatch(r"insightagent_stage35_test_[a-z0-9]{1,12}", database):
        stem = database
    else:
        raise ValueError(
            "Select insightagent_ai or a dedicated Stage 3.5 test database."
        )
    return Roles(f"{stem}_owner", f"{stem}_loader", f"{stem}_reader")


def authentication_rules(database: str, administrator: str) -> str:
    """Return entries to place before the shared server's generic HBA rules."""
    roles = project_roles(database)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", administrator):
        raise ValueError("Use a simple local peer administrator name.")
    users = f"{roles.loader},{roles.reader}"
    return (
        "\n".join(
            (
                f"# InsightAgent scoped access for {database}",
                f'local {database} "{administrator}" peer',
                f"local {database} {users} scram-sha-256",
                f"local {database} all reject",
                f"host {database} all all reject",
                f"local all {users} reject",
                f"host all {users} all reject",
                f"local replication {users} reject",
                f"host replication {users} all reject",
            )
        )
        + "\n"
    )


def _ensure_role(connection: psycopg.Connection, name: str, login: bool) -> None:
    attributes = connection.execute(
        """
        SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication,
               rolbypassrls, rolinherit,
               EXISTS (SELECT 1 FROM pg_auth_members WHERE member=pg_roles.oid)
        FROM pg_roles WHERE rolname = %s
        """,
        (name,),
    ).fetchone()
    if attributes is None:
        connection.execute(
            sql.SQL(
                "CREATE ROLE {} {} NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE "
                "NOREPLICATION NOBYPASSRLS"
            ).format(sql.Identifier(name), sql.SQL("LOGIN" if login else "NOLOGIN"))
        )
    elif attributes != (login, False, False, False, False, False, False, False):
        raise ValueError(f"Existing project role has unexpected privileges: {name}.")


def _apply_grants(connection: psycopg.Connection, database: str, roles: Roles) -> None:
    target, owner, loader, reader = map(
        sql.Identifier, (database, roles.owner, roles.loader, roles.reader)
    )
    # Only known project objects are transferred. Identity sequence ownership follows its table.
    statements = (
        ("ALTER SCHEMA taxi OWNER TO {}", owner),
        ("ALTER SCHEMA reporting OWNER TO {}", owner),
        ("ALTER TABLE taxi.schema_migration OWNER TO {}", owner),
        ("ALTER TABLE taxi.ingestion_batch OWNER TO {}", owner),
        ("ALTER TABLE taxi.trip_fact OWNER TO {}", owner),
        ("ALTER TABLE taxi.batch_quality_report OWNER TO {}", owner),
        ("ALTER TABLE taxi.taxi_zone OWNER TO {}", owner),
        ("ALTER VIEW reporting.trip_metrics OWNER TO {}", owner),
        ("ALTER VIEW reporting.zone_lookup OWNER TO {}", owner),
        ("ALTER VIEW reporting.batch_quality OWNER TO {}", owner),
        ("REVOKE ALL ON DATABASE {} FROM PUBLIC", target),
        ("REVOKE ALL ON SCHEMA public, taxi, reporting FROM PUBLIC",),
        ("REVOKE ALL ON DATABASE {} FROM {}, {}", target, loader, reader),
        ("REVOKE ALL ON SCHEMA public, taxi, reporting FROM {}, {}", loader, reader),
        (
            "REVOKE ALL ON ALL TABLES IN SCHEMA taxi, reporting FROM {}, {}",
            loader,
            reader,
        ),
        (
            "REVOKE ALL ON ALL SEQUENCES IN SCHEMA taxi, reporting FROM {}, {}",
            loader,
            reader,
        ),
        (
            "REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public, taxi, reporting FROM {}, {}",
            loader,
            reader,
        ),
        ("REVOKE ALL ON ALL TABLES IN SCHEMA taxi, reporting FROM PUBLIC",),
        ("REVOKE ALL ON ALL SEQUENCES IN SCHEMA taxi, reporting FROM PUBLIC",),
        (
            "REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA public, taxi, reporting FROM PUBLIC",
        ),
        (
            (
                "REVOKE EXECUTE ON FUNCTION pg_catalog.lo_create(oid), "
                "pg_catalog.lo_creat(integer), pg_catalog.lo_from_bytea(oid, bytea), "
                "pg_catalog.lo_put(oid, bigint, bytea), pg_catalog.lo_unlink(oid), "
                "pg_catalog.lowrite(integer, bytea), pg_catalog.lo_truncate(integer, integer), "
                "pg_catalog.lo_truncate64(integer, bigint) FROM PUBLIC"
            ),
        ),
        ("GRANT CONNECT, CREATE ON DATABASE {} TO {}", target, owner),
        ("GRANT CONNECT, TEMPORARY ON DATABASE {} TO {}", target, loader),
        ("GRANT CONNECT ON DATABASE {} TO {}", target, reader),
        ("GRANT USAGE ON SCHEMA taxi TO {}", loader),
        ("GRANT SELECT ON taxi.schema_migration TO {}", loader),
        (
            "GRANT SELECT, INSERT ON taxi.ingestion_batch, taxi.trip_fact, taxi.batch_quality_report, taxi.taxi_zone TO {}",
            loader,
        ),
        ("GRANT USAGE ON SCHEMA reporting TO {}", reader),
        (
            (
                "GRANT SELECT ON reporting.trip_metrics, reporting.zone_lookup, "
                "reporting.batch_quality TO {}"
            ),
            reader,
        ),
        (
            "ALTER DEFAULT PRIVILEGES FOR ROLE {} REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC",
            owner,
        ),
        (
            "ALTER DEFAULT PRIVILEGES FOR ROLE {} REVOKE ALL ON TABLES FROM PUBLIC",
            owner,
        ),
        (
            "ALTER DEFAULT PRIVILEGES FOR ROLE {} REVOKE ALL ON SEQUENCES FROM PUBLIC",
            owner,
        ),
        (
            "ALTER ROLE {} IN DATABASE {} SET search_path = pg_catalog, reporting",
            reader,
            target,
        ),
        (
            "ALTER ROLE {} IN DATABASE {} SET default_transaction_read_only = on",
            reader,
            target,
        ),
        ("ALTER ROLE {} IN DATABASE {} SET statement_timeout = '5s'", reader, target),
        ("ALTER ROLE {} IN DATABASE {} SET lock_timeout = '2s'", reader, target),
        (
            "ALTER ROLE {} IN DATABASE {} SET idle_in_transaction_session_timeout = '15s'",
            reader,
            target,
        ),
        ("ALTER ROLE {} IN DATABASE {} SET search_path = pg_catalog", loader, target),
    )
    for statement, *identifiers in statements:
        connection.execute(sql.SQL(statement).format(*identifiers))


def provision(connection: psycopg.Connection, *, passfile: Path | None = None) -> Roles:
    """Apply grants atomically and optionally initialise two separate SCRAM passwords."""
    database = connection.info.dbname
    roles = project_roles(database)
    if connection.info.host and not connection.info.host.startswith("/"):
        raise ValueError("Provision the database through a local Unix socket.")
    if passfile is not None and not passfile.name.startswith(".env."):
        raise ValueError("Use an ignored .env.* path for the private passfile.")

    incoming = None
    try:
        with connection.transaction():
            connection.execute("SET LOCAL search_path = pg_catalog")
            connection.execute("SELECT pg_advisory_xact_lock(918211, 35)")
            for name, login in (
                (roles.owner, False),
                (roles.loader, True),
                (roles.reader, True),
            ):
                _ensure_role(connection, name, login)
            _apply_grants(connection, database, roles)
            if passfile is not None:
                incoming = os.open(
                    passfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                )
                with os.fdopen(incoming, "w", encoding="utf-8") as handle:
                    for name in (roles.loader, roles.reader):
                        password = secrets.token_urlsafe(36)
                        verifier = connection.pgconn.encrypt_password(
                            password.encode(), name.encode(), b"scram-sha-256"
                        ).decode()
                        # Send a SCRAM verifier, never the generated plaintext.
                        connection.execute(
                            sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                                sql.Identifier(name), sql.Literal(verifier)
                            )
                        )
                        handle.write(
                            f"localhost:{connection.info.port}:{database}:{name}:{password}\n"
                        )
    except BaseException:
        if incoming is not None and passfile is not None:
            passfile.unlink(missing_ok=True)
        raise
    return roles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--init-passfile", type=Path)
    parser.add_argument("--print-hba", metavar="PEER_ADMIN")
    args = parser.parse_args()
    try:
        if args.print_hba:
            print(authentication_rules(args.database, args.print_hba), end="")
            return
        project_roles(args.database)
        with psycopg.connect(dbname=args.database, connect_timeout=3) as connection:
            provision(connection, passfile=args.init_passfile)
    except (ValueError, OSError, psycopg.Error) as exc:
        parser.exit(
            1,
            f"Security setup failed ({type(exc).__name__}). Check the database, role and passfile settings.\n",
        )
    print(f"Applied scoped grants in {args.database}.")


if __name__ == "__main__":
    main()
