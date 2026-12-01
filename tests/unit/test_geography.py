"""Reconciliation, borough rules, reader adapter and SQL boundaries for geography."""

import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import psycopg
import pytest
from psycopg.pq import TransactionStatus

from app.frontend import data, geography
from app.frontend.config import ReaderSettings
from app.frontend.geography import NO_ZONE, ZoneInfo
from src.database.analytics import QUERIES, QUERY_DIR, ReportingPeriod, run_query

JANUARY = ReportingPeriod(date(2025, 1, 1))
REFERENCE = {
    1: ZoneInfo(1, "Alpha", "Manhattan", "Yellow Zone"),
    2: ZoneInfo(2, "Beta", "Manhattan", "Yellow Zone"),
    3: ZoneInfo(3, "Gamma", "Queens", "Boro Zone"),
    4: ZoneInfo(4, "Newark Airport", "EWR", "EWR"),
    264: ZoneInfo(264, "N/A", "Unknown", "N/A"),
    265: ZoneInfo(265, "Outside of NYC", "N/A", "N/A"),
}
TRIPS = {1: 50, 2: 30, 3: 10, 4: 5, 264: 3, 265: 1, None: 1}
FARES = {  # zone: (fare-eligible records, signed total, SQL average)
    1: (48, 960.0, 20.0),
    2: (30, -15.0, -0.5),
    3: (10, 300.0, 30.0),
    4: (5, 400.0, 80.0),
    264: (3, 30.0, 10.0),
    265: (1, 50.0, 50.0),
    None: (1, 10.0, 10.0),
}
FLOWS = [
    ("Manhattan", "Manhattan", 60),
    ("Manhattan", "Queens", 15),
    ("Manhattan", None, 5),
    ("Queens", "Manhattan", 10),
    ("EWR", "EWR", 5),
    ("Unknown", "Manhattan", 3),
    ("N/A", "N/A", 1),
    (None, None, 1),
]


def trip_rows(trips=TRIPS):
    return [
        {"pickup_zone_id": k, "pickup_zone_name": None, "recorded_trips": v}
        for k, v in trips.items()
    ]


def fare_rows(fares=FARES):
    return [
        {
            "pickup_zone_id": k,
            "pickup_zone_name": None,
            "fare_eligible_trips": n,
            "signed_fare_total": total,
            "average_recorded_fare": average,
        }
        for k, (n, total, average) in fares.items()
    ]


def flow_rows(flows=FLOWS):
    return [
        {"pickup_borough": p, "dropoff_borough": d, "recorded_trips": n}
        for p, d, n in flows
    ]


def pair_rows(pairs=((1, 2, 20), (2, 1, 10))):
    return [
        {"pickup_zone_id": p, "dropoff_zone_id": d, "recorded_trips": n}
        for p, d, n in pairs
    ]


SUMMARY = {
    "recorded_trips": 100,
    "fare_eligible_trips": 98,
    "signed_fare_total": 1735.0,
}


def snapshot(**overrides):
    args = {
        "summary": SUMMARY,
        "trip_rows": trip_rows(),
        "fare_rows": fare_rows(),
        "flow_rows": flow_rows(),
        "pair_rows": pair_rows(),
        "reference": REFERENCE,
    } | overrides
    return geography.build_snapshot(**args)


def test_zone_labels_and_special_categories_are_kept():
    zones = {z.location_id: z for z in snapshot().zones}
    assert [z.location_id for z in snapshot().zones][:3] == [1, 2, 3]  # ranked by trips
    assert zones[4].category == "Newark Airport (EWR)"
    assert zones[264].category == "Unknown location (TLC)"
    assert zones[264].label == "Unknown location, TLC N/A (264)"
    assert zones[265].category == "Outside NYC (TLC)"
    assert zones[None].category == NO_ZONE and zones[None].label == "Missing zone ID"
    assert sum(z.recorded_trips for z in zones.values()) == 100  # nothing dropped


def test_borough_totals_use_record_denominators_and_observed_categories():
    categories = {c.category: c for c in snapshot().categories}
    assert list(categories) == [
        "Manhattan",
        "Queens",
        "Newark Airport (EWR)",
        "Unknown location (TLC)",
        "Outside NYC (TLC)",
        NO_ZONE,
    ]  # Bronx, Brooklyn and Staten Island are absent from the data, so not shown
    manhattan = categories["Manhattan"]
    assert (
        manhattan.is_nyc_borough
        and not categories["Newark Airport (EWR)"].is_nyc_borough
    )
    assert manhattan.recorded_trips == 80 and manhattan.trip_share == pytest.approx(0.8)
    assert manhattan.fare_eligible_trips == 78
    assert manhattan.signed_fare_total == pytest.approx(945.0)
    # 945 / 78 records, not the mean of the zone averages (20 and -0.5).
    assert manhattan.average_recorded_fare == pytest.approx(945 / 78)
    assert manhattan.zones_with_trips == 2
    assert sum(c.trip_share for c in categories.values()) == pytest.approx(1)


def test_directional_borough_flows_keep_unknown_and_missing_groups():
    flows = {(f.pickup, f.dropoff): f.recorded_trips for f in snapshot().flows}
    assert flows[("Manhattan", "Queens")] == 15 and flows[("Queens", "Manhattan")] == 10
    assert flows[("Manhattan", NO_ZONE)] == 5
    assert flows[("Unknown location (TLC)", "Manhattan")] == 3
    assert flows[(NO_ZONE, NO_ZONE)] == 1


def test_small_float_differences_reconcile():
    summary = SUMMARY | {"signed_fare_total": 1735.0 + 1e-7}
    assert snapshot(summary=summary).signed_fare_total == pytest.approx(1735.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"summary": SUMMARY | {"recorded_trips": 101}}, "Pickup-zone trips"),
        ({"summary": SUMMARY | {"fare_eligible_trips": 97}}, "Fare-eligible"),
        ({"summary": SUMMARY | {"signed_fare_total": 1736.0}}, "Signed zone fares"),
        ({"flow_rows": flow_rows(FLOWS[:-1])}, "Borough flows do not"),
        (
            {"flow_rows": flow_rows([("Queens", "Brooklyn", 60), *FLOWS[1:]])},
            "disagree",
        ),
        ({"trip_rows": trip_rows() * 200}, "truncated"),
        ({"trip_rows": trip_rows() + trip_rows({1: 0})}, "Duplicate"),
    ],
)
def test_inconsistent_results_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        snapshot(**overrides)


def test_borough_pairs_and_focus_destinations_are_checked():
    assert snapshot(pickup_borough="Manhattan").top_pairs[0].pickup == "Alpha (1)"
    with pytest.raises(ValueError, match="outside the selected"):
        snapshot(pickup_borough="Queens")
    destinations = [
        {"dropoff_zone_id": 2, "recorded_trips": 40},
        {"dropoff_zone_id": None, "recorded_trips": 10},
    ]
    result = snapshot(destination_rows=destinations, focus_zone=1)
    assert [z.label for z in result.destinations] == ["Beta (2)", "Missing zone ID"]
    with pytest.raises(ValueError, match="Destination"):
        snapshot(destination_rows=destinations[:1], focus_zone=1)


def test_rankings_by_metric_top_n_and_fare_threshold():
    zones = snapshot().zones
    ranked, _ = geography.rank_zones(zones, "recorded_trips", 3, min_fare_trips=5)
    assert [z.location_id for z in ranked] == [1, 2, 3]
    ranked, _ = geography.rank_zones(zones, "signed_fare_total", 2, min_fare_trips=5)
    assert [z.location_id for z in ranked] == [1, 4]
    ranked, excluded = geography.rank_zones(
        zones, "average_recorded_fare", 10, min_fare_trips=5
    )
    assert [z.location_id for z in ranked] == [4, 3, 1, 2]  # negative average kept last
    assert excluded == 3  # zones 264, 265 and the missing ID have fewer than five
    manhattan = geography.zones_in(zones, "Manhattan")
    assert {z.location_id for z in manhattan} == {1, 2}
    assert geography.zones_in(zones, None) == list(zones)


def test_mapped_coverage_separates_zones_without_geometry():
    mapped, unmapped, reasons = geography.mapped_coverage(
        snapshot().zones, {1, 2, 3, 4}
    )
    assert (mapped, unmapped) == (95, 5)
    assert reasons == {
        "Unknown location, TLC N/A (264)": 3,
        "Outside of NYC (265)": 1,
        "Missing zone ID": 1,
    }


def test_unexpected_official_label_is_shown_verbatim():
    assert geography.category_of("Atlantis") == "Atlantis"
    assert geography.category_order(["Atlantis", "Queens", NO_ZONE]) == [
        "Queens",
        "Atlantis",
        NO_ZONE,
    ]


def settings(tmp_path: Path) -> ReaderSettings:
    passfile = tmp_path / ".pgpass"
    passfile.write_text("", encoding="utf-8")
    passfile.chmod(0o600)
    return ReaderSettings.from_environment({"PGPASSFILE": str(passfile)})


def fake_queries(monkeypatch, results=None, error=None):
    rows = {
        "kpi_summary": [SUMMARY],
        "top_pickup_zones": trip_rows(),
        "signed_fares_by_zone": fare_rows(),
        "borough_flows": flow_rows(),
        "zone_pair_flows": pair_rows(),
        "zone_flows": [{"dropoff_zone_id": 2, "recorded_trips": 50}],
    } | (results or {})

    def run(connection, name, period, **options):
        if error is not None and name == error[0]:
            raise error[1]
        return rows[name]

    named = MagicMock(side_effect=run)
    monkeypatch.setattr(data.psycopg, "connect", MagicMock())
    monkeypatch.setattr(data, "run_query", named)
    return named


def test_adapter_uses_named_queries_with_bound_filters(monkeypatch, tmp_path):
    named = fake_queries(monkeypatch)
    period = ReportingPeriod(
        date(2025, 1, 1), datetime(2025, 1, 2), datetime(2025, 1, 9)
    )
    result = data.load_geography(
        settings(tmp_path),
        period,
        REFERENCE,
        pickup_borough="Manhattan",
        focus_zone=1,
        top_n=5,
    )
    assert result.recorded_trips == 100
    calls = {call.args[1]: call.kwargs for call in named.call_args_list}
    # The queries run concurrently, so call order is not defined: check the set.
    assert sorted(calls) == sorted(
        [
            "kpi_summary",
            "top_pickup_zones",
            "signed_fares_by_zone",
            "borough_flows",
            "zone_pair_flows",
            "zone_flows",
        ]
    )
    assert all(call.args[2] == period for call in named.call_args_list)
    assert calls["zone_pair_flows"] | {} == {
        "pickup_borough": "Manhattan",
        "limit": 5,
        "timeout_ms": data.TIMEOUT_MS,
    }
    assert calls["zone_flows"]["pickup_zone"] == 1
    assert calls["top_pickup_zones"]["limit"] == geography.COMPLETE_LIMIT
    assert "pickup_borough" not in calls["top_pickup_zones"]


def test_adapter_empty_selection_skips_other_queries(monkeypatch, tmp_path):
    named = fake_queries(
        monkeypatch, {"kpi_summary": [SUMMARY | {"recorded_trips": 0}]}
    )
    assert (
        data.load_geography(
            settings(tmp_path),
            JANUARY,
            REFERENCE,
            pickup_borough=None,
            focus_zone=None,
            top_n=10,
        )
        is None
    )
    assert [call.args[1] for call in named.call_args_list] == ["kpi_summary"]


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            ("borough_flows", psycopg.errors.QueryCanceled("timeout")),
            "temporarily unavailable",
        ),
        (
            ("top_pickup_zones", psycopg.OperationalError("down")),
            "temporarily unavailable",
        ),
    ],
)
def test_adapter_failures_and_timeouts_are_safe(monkeypatch, tmp_path, error, message):
    fake_queries(monkeypatch, error=error)
    with pytest.raises(data.DashboardDataError, match=message) as caught:
        data.load_geography(
            settings(tmp_path),
            JANUARY,
            REFERENCE,
            pickup_borough=None,
            focus_zone=None,
            top_n=10,
        )
    assert "timeout" not in str(caught.value) and "down" not in str(caught.value)


def test_adapter_reports_unreconciled_totals(monkeypatch, tmp_path):
    fake_queries(monkeypatch, {"borough_flows": flow_rows(FLOWS[:-1])})
    with pytest.raises(data.DashboardDataError, match="do not reconcile"):
        data.load_geography(
            settings(tmp_path),
            JANUARY,
            REFERENCE,
            pickup_borough=None,
            focus_zone=None,
            top_n=10,
        )


def test_adapter_rejects_periods_outside_the_source_month(monkeypatch, tmp_path):
    connect = MagicMock()
    monkeypatch.setattr(data.psycopg, "connect", connect)
    period = ReportingPeriod(date(2025, 1, 1), end=datetime(2025, 2, 5))
    with pytest.raises(data.DashboardDataError, match="within the source month"):
        data.load_geography(
            settings(tmp_path),
            period,
            REFERENCE,
            pickup_borough=None,
            focus_zone=None,
            top_n=10,
        )
    connect.assert_not_called()


def test_zone_reference_must_be_unique(monkeypatch, tmp_path):
    row = {
        "location_id": 1,
        "zone_name": "A",
        "borough": "Bronx",
        "service_zone": "Boro Zone",
    }
    fake_queries(monkeypatch, {"zone_reference": [row, row]})
    with pytest.raises(data.DashboardDataError, match="zone reference"):
        data.load_zone_reference(settings(tmp_path), JANUARY)


def idle_connection() -> MagicMock:
    connection = MagicMock()
    connection.info.transaction_status = TransactionStatus.IDLE
    return connection


@pytest.mark.parametrize("value", [7, "", "x" * 65, "Queens\n", b"Queens"])
def test_run_query_rejects_malformed_borough_values(value):
    with pytest.raises(ValueError, match="pickup_borough"):
        run_query(idle_connection(), "zone_pair_flows", JANUARY, pickup_borough=value)


def test_borough_label_is_bound_never_interpolated():
    connection = idle_connection()
    hostile = "Queens'; DROP TABLE taxi.trip_fact; --"
    run_query(connection, "zone_pair_flows", JANUARY, pickup_borough=hostile, limit=5)
    cursor = connection.cursor.return_value.__enter__.return_value
    statement, parameters = cursor.execute.call_args.args
    assert hostile not in statement and "DROP" not in statement
    assert parameters["pickup_borough"] == hostile and parameters["limit"] == 5
    statements = [call.args[0] for call in connection.execute.call_args_list]
    assert statements[0] == "SET TRANSACTION READ ONLY"


def test_new_queries_are_registered_and_read_only_reporting_views():
    assert {"zone_reference", "borough_flows", "zone_pair_flows"} <= set(QUERIES)
    allowed = {
        "reporting.trip_metrics",
        "reporting.zone_lookup",
        "reporting.batch_quality",
    }
    for name in ("scope", *QUERIES):
        text = (QUERY_DIR / f"{name}.sql").read_text(encoding="utf-8")
        # Every schema-qualified relation must be one of the reader views.
        relations = set(
            re.findall(r"\b(?:FROM|JOIN)\s+([a-z_]+\.[a-z_]+)", text, re.IGNORECASE)
        )
        assert relations <= allowed, (name, relations - allowed)
        assert "taxi." not in text, name
        assert not re.search(
            r"\b(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|GRANT|TRUNCATE|COPY)\b",
            text,
            re.IGNORECASE,
        ), name
        assert "{" not in text  # no Python string formatting in SQL files


MIGRATIONS = Path(__file__).resolve().parents[2] / "src/database/migrations"


def test_earlier_migrations_are_unchanged_and_003_only_extends_the_view():
    # SHA-256 values recorded in the application ledger before Stage 4.3.
    recorded = {
        "001_taxi_core.sql": "1e5a4eb4517deaf8a911cdc276e3779945c7f4fce0a98f16d4d116f0f23e9d81",
        "002_reporting_views.sql": "c8947ac64e62a547b64a099429ebe912b75acebd6cb3df41c350afc08f704360",
    }
    for name, digest in recorded.items():
        assert hashlib.sha256((MIGRATIONS / name).read_bytes()).hexdigest() == digest
    text = (MIGRATIONS / "003_zone_lookup_boroughs.sql").read_text(encoding="utf-8")
    body = " ".join(
        " ".join(line.split())
        for line in text.splitlines()
        if not line.startswith("--")
    )
    assert "GRANT" not in body
    assert re.search(
        r"CREATE OR REPLACE VIEW reporting\.zone_lookup AS SELECT location_id, zone_name, borough, service_zone FROM taxi\.taxi_zone",
        body,
    )
    assert "REVOKE ALL ON reporting.zone_lookup FROM PUBLIC" in body
