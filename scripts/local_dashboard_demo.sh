#!/bin/bash
# Start a loopback Streamlit demo with a fresh, socket-only synthetic database.
set -euo pipefail
umask 077
export LC_ALL=C

cd "$(dirname "$0")/.."
python_bin=${INSIGHTAGENT_DEMO_PYTHON:-"$PWD/.venv/bin/python"}
pg_bin=${INSIGHTAGENT_DEMO_PGBIN:?Set INSIGHTAGENT_DEMO_PGBIN to the PostgreSQL 18 bin directory.}
web_port=${INSIGHTAGENT_DEMO_PORT:-8515}
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
sandbox=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/ia-demo.XXXXXXXX")
sandbox=$(cd "$sandbox" && pwd -P)
socket="$sandbox/socket"
mkdir "$socket"
user=$(/usr/bin/id -un)
export PATH="$pg_bin:/usr/bin:/bin"
export PYTHONPATH="$PWD"
export PGHOST="$socket" PGPORT=5432 PGUSER="$user"
unset PGDATABASE PGPASSFILE PGPASSWORD PGSERVICE PGSERVICEFILE PGHOSTADDR PGOPTIONS PGREQUIREAUTH

initdb -D "$sandbox/cluster" --encoding=UTF8 --auth-local=peer --auth-host=reject > "$sandbox/init.log"
{
    "$python_bin" -m src.database.security --database insightagent_ai --print-hba "$user"
    cat "$sandbox/cluster/pg_hba.conf"
} > "$sandbox/hba"
mv "$sandbox/hba" "$sandbox/cluster/pg_hba.conf"
pg_ctl -D "$sandbox/cluster" -l "$sandbox/postgres.log" \
    -o "-h '' -k '$socket'" -w start
app_pid=
cleanup() {
    if [[ -n "$app_pid" ]]; then
        kill -TERM "$app_pid" 2>/dev/null || true
        wait "$app_pid" 2>/dev/null || true
    fi
    pg_ctl -D "$sandbox/cluster" -m fast -w stop
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
createdb insightagent_ai

"$python_bin" - "$sandbox" <<'PY'
import sys
from pathlib import Path

import psycopg

from scripts.synthetic_month import make_bundle
from src.database.ingest import load_month
from src.database.migrate import apply_migrations
from src.database.security import provision
from src.database.zones import load_lookup

sandbox = Path(sys.argv[1])
raw, bundle = make_bundle(sandbox / "source")
with psycopg.connect(dbname="insightagent_ai", autocommit=True) as connection:
    expected = (str(sandbox / "cluster"),)
    if connection.execute("SHOW data_directory").fetchone() != expected:
        raise RuntimeError("The dashboard demo requires its isolated database.")
    apply_migrations(connection)
    lookup = sandbox / "zones.csv"
    lookup.write_text(
        "LocationID,Borough,Zone,service_zone\n"
        "1,Manhattan,Synthetic North,Yellow\n"
        "2,Manhattan,Synthetic South,Yellow\n",
        encoding="utf-8",
    )
    load_lookup(connection, lookup, expected_count=2)
    load_month(connection, raw, bundle)
    passfile = sandbox / ".env.demo-passfile"
    provision(connection, passfile=passfile)
    # The standard provisioner writes localhost for the default socket.
    host = str(sandbox / "socket").replace("\\", "\\\\").replace(":", "\\:")
    entries = [line.partition(":")[2] for line in passfile.read_text().splitlines()]
    passfile.write_text("".join(f"{host}:{entry}\n" for entry in entries))
PY

printf 'Synthetic PostgreSQL workspace: %s\n' "$sandbox"
export PGUSER=insightagent_reader PGPASSFILE="$sandbox/.env.demo-passfile"
export INSIGHTAGENT_SYNTHETIC_DEMO=1 INSIGHTAGENT_DEMO_PORT="$web_port"
export INSIGHTAGENT_PORTFOLIO_DASHBOARD_ONLY=1
"$python_bin" -m streamlit run app/frontend/dashboard.py \
    --server.address=127.0.0.1 --server.port="$web_port" \
    --server.headless=true --browser.gatherUsageStats=false &
app_pid=$!
wait "$app_pid"
