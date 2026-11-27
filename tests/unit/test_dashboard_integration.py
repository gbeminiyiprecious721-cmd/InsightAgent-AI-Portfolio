"""Stage 4.5: concurrent reads, cache safety, filter scope and navigation across pages."""

import threading
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import psycopg
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_dashboard import snapshot as overview_snapshot
from test_geography import REFERENCE
from test_geography import snapshot as geo_snapshot
from test_quality import batch_row, live, summary

from app.frontend import (
    components,
    data,
    geo_components,
    quality,
    quality_components,
)
from app.frontend.config import ReaderSettings
from app.frontend.geo_map import MapUnavailable
from app.frontend.navigation import PAGES
from src.database.analytics import ReportingPeriod

ENTRY = Path(__file__).resolve().parents[2] / "app/frontend/dashboard.py"
JANUARY = ReportingPeriod(date(2025, 1, 1))


def reader(tmp_path: Path) -> ReaderSettings:
    passfile = tmp_path / ".pgpass"
    passfile.write_text("", encoding="utf-8")
    passfile.chmod(0o600)
    return ReaderSettings.from_environment({"PGPASSFILE": str(passfile)})


# Concurrent reads ----------------------------------------------------------


def test_parallel_queries_use_one_connection_each_and_keep_names(monkeypatch, tmp_path):
    connect = MagicMock()
    threads = set()
    # The fake queries finish instantly, so under CPU contention one idle worker
    # could run every job and a "more than one thread" check would be flaky
    # (reproduced in Stage 5.5). Instead the first two queries must overlap:
    # the barrier only releases if two workers run at the same time.
    overlap = threading.Barrier(2, timeout=10)
    calls = []
    lock = threading.Lock()

    def query(connection, name, period, **options):
        threads.add(threading.current_thread().name)
        with lock:
            calls.append(name)
            first_two = len(calls) <= 2
        if first_two:
            overlap.wait()
        return [{"query": name, "period": period, **options}]

    monkeypatch.setattr(data.psycopg, "connect", connect)
    monkeypatch.setattr(data, "run_query", query)
    jobs = {
        name: (name, JANUARY, {"limit": index + 1})
        for index, name in enumerate(("a", "b", "c", "d", "e", "f", "g"))
    }
    results = data.run_parallel(reader(tmp_path), jobs)
    assert {name: rows[0]["query"] for name, rows in results.items()} == {
        name: name for name in jobs
    }
    assert results["c"][0]["limit"] == 3 and results["c"][0]["period"] == JANUARY
    assert connect.call_count == 7  # never a shared connection across threads
    assert 1 < len(threads) <= data.MAX_PARALLEL_QUERIES
    assert data.run_parallel(reader(tmp_path), {}) == {}


def test_one_failed_query_returns_no_partial_results(monkeypatch, tmp_path):
    def query(connection, name, *args, **kwargs):
        if name == "borough_flows":
            raise psycopg.errors.QueryCanceled("statement timeout on /private/path")
        return [{"recorded_trips": 1}]

    monkeypatch.setattr(data.psycopg, "connect", MagicMock())
    monkeypatch.setattr(data, "run_query", query)
    with pytest.raises(data.DashboardDataError) as caught:
        data.load_geography(
            reader(tmp_path),
            JANUARY,
            REFERENCE,
            pickup_borough=None,
            focus_zone=None,
            top_n=10,
        )
    assert str(caught.value) == "The reporting database is temporarily unavailable."
    assert "/private" not in str(caught.value)


def test_loaders_issue_the_same_queries_with_the_same_filters(monkeypatch, tmp_path):
    calls = []

    def query(connection, name, period, **options):
        calls.append((name, period, options.get("pickup_zone")))
        if name == "kpi_summary":
            return [{"recorded_trips": 0}]
        return []

    monkeypatch.setattr(data.psycopg, "connect", MagicMock())
    monkeypatch.setattr(data, "run_query", query)
    period = ReportingPeriod(
        date(2025, 1, 1), datetime(2025, 1, 3), datetime(2025, 1, 5)
    )
    # An empty selection stops after the KPI query on both pages.
    assert data.load_dashboard(reader(tmp_path), period, 161) is None
    assert (
        data.load_geography(
            reader(tmp_path),
            period,
            REFERENCE,
            pickup_borough=None,
            focus_zone=1,
            top_n=5,
        )
        is None
    )
    assert [name for name, *_ in calls] == ["kpi_summary", "kpi_summary"]
    assert calls[0] == ("kpi_summary", period, 161)
    assert calls[1] == ("kpi_summary", period, None)


def test_geography_adds_the_destination_query_only_for_a_focus_zone(
    monkeypatch, tmp_path
):
    jobs = {}

    def parallel(settings, requested):
        jobs.update(requested)
        raise data.DashboardDataError("stop after recording the jobs")

    monkeypatch.setattr(data, "_run_one", lambda *_: [{"recorded_trips": 5}])
    monkeypatch.setattr(data, "run_parallel", parallel)
    for focus in (None, 2):
        jobs.clear()
        with pytest.raises(data.DashboardDataError):
            data.load_geography(
                reader(tmp_path),
                JANUARY,
                REFERENCE,
                pickup_borough="Queens",
                focus_zone=focus,
                top_n=5,
            )
        expected = {
            "top_pickup_zones",
            "signed_fares_by_zone",
            "borough_flows",
            "zone_pair_flows",
        }
        assert set(jobs) == (expected if focus is None else expected | {"zone_flows"})
        assert jobs["zone_pair_flows"][2]["pickup_borough"] == "Queens"
        assert all(period == JANUARY for _, period, _ in jobs.values())


# Cache safety -----------------------------------------------------------


@pytest.fixture
def clear_caches():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_cache_keys_follow_filters_and_never_keep_failures(
    monkeypatch, tmp_path, clear_caches
):
    loads = MagicMock(
        side_effect=[
            data.DashboardDataError("down"),
            overview_snapshot(),
            overview_snapshot(),
            overview_snapshot(),
        ]
    )
    monkeypatch.setattr(data, "load_dashboard", loads)
    config = reader(tmp_path)
    with pytest.raises(data.DashboardDataError):
        components.get_dashboard(config, JANUARY, None)
    components.get_dashboard(config, JANUARY, None)  # the failure was not cached
    components.get_dashboard(config, JANUARY, None)  # cached
    assert loads.call_count == 2
    components.get_dashboard(config, JANUARY, 161)  # another zone is another key
    assert loads.call_count == 3


def test_quality_caches_follow_batch_identity(monkeypatch, tmp_path, clear_caches):
    counts = MagicMock(side_effect=lambda *_: live())
    monkeypatch.setattr(data, "load_live_counts", counts)
    config = reader(tmp_path)
    first = quality.parse_batch(batch_row())
    reloaded = quality.parse_batch(batch_row(loaded_at=datetime(2025, 4, 1)))
    quality_components.get_live_counts(config, first)
    quality_components.get_live_counts(config, first)
    assert counts.call_count == 1
    # Same month, but a reloaded batch: the old recount is not reused.
    quality_components.get_live_counts(config, reloaded)
    assert counts.call_count == 2


# Date boundaries and filter scope ------------------------------------------


@pytest.mark.parametrize(
    ("dates", "bounds"),
    [
        (
            (date(2025, 1, 1), date(2025, 1, 31)),
            (datetime(2025, 1, 1), datetime(2025, 2, 1)),
        ),
        (
            (date(2025, 1, 31), date(2025, 1, 31)),
            (datetime(2025, 1, 31), datetime(2025, 2, 1)),
        ),
        ((date(2025, 1, 1), date(2025, 2, 1)), None),  # beyond the source month
        ((date(2024, 12, 31), date(2025, 1, 2)), None),  # before it
        ((date(2025, 1, 5), date(2025, 1, 4)), None),  # reversed
        ((date(2025, 1, 5),), None),  # still choosing the end date
    ],
)
def test_pickup_dates_are_inclusive_and_bounded_by_the_month(dates, bounds):
    period = data.pickup_period(date(2025, 1, 1), dates)
    assert (period if period is None else (period.start, period.end)) == bounds


# Navigation and page isolation ---------------------------------------------


@pytest.fixture
def app(monkeypatch, tmp_path, clear_caches):
    config = reader(tmp_path)
    monkeypatch.setattr(
        ReaderSettings, "from_environment", staticmethod(lambda: config)
    )
    overview = MagicMock(side_effect=lambda *_: overview_snapshot())
    geo = MagicMock(side_effect=lambda *_: geo_snapshot())
    ranged = MagicMock(side_effect=lambda *_: quality.range_eligibility(summary()))
    monkeypatch.setattr(components, "get_zones", lambda *_: {161: "Midtown Center"})
    monkeypatch.setattr(components, "get_dashboard", overview)
    monkeypatch.setattr(geo_components, "get_reference", lambda *_: REFERENCE)
    monkeypatch.setattr(geo_components, "get_geography", geo)

    def no_map(*_):
        raise MapUnavailable("The official zone map has not been prepared.")

    monkeypatch.setattr(geo_components, "get_zone_map", no_map)
    monkeypatch.setattr(
        quality_components,
        "get_batches",
        lambda *_: quality.parse_batches([batch_row()]),
    )
    monkeypatch.setattr(quality_components, "get_live_counts", lambda *_: live())
    monkeypatch.setattr(quality_components, "get_range_eligibility", ranged)
    # Planned pages must never open a database connection.
    monkeypatch.setattr(
        psycopg, "connect", MagicMock(side_effect=AssertionError("unexpected connect"))
    )
    test = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    return test, overview, geo, ranged


def test_every_page_is_reachable_and_filters_stay_on_their_page(app):
    test, overview, geo, ranged = app
    assert not test.exception
    test.date_input[0].set_value((date(2025, 1, 10), date(2025, 1, 12)))
    test.button[0].click().run()
    narrowed = overview.call_args.args[1]
    assert (narrowed.start, narrowed.end) == (
        datetime(2025, 1, 10),
        datetime(2025, 1, 13),
    )
    # The Geographic and Data Quality pages start from their own full-month defaults.
    test.switch_page("app_pages/geography.py").run()
    assert not test.exception and [t.value for t in test.title] == [
        "Geographic intelligence"
    ]
    period = geo.call_args.args[2]
    assert (period.start, period.end) == (datetime(2025, 1, 1), datetime(2025, 2, 1))
    test.switch_page("app_pages/quality.py").run()
    assert not test.exception and [t.value for t in test.title] == ["Data quality"]
    period = ranged.call_args.args[2]
    assert (period.start, period.end) == (datetime(2025, 1, 1), datetime(2025, 2, 1))
    # Returning to the overview starts again from its defaults: Streamlit discards
    # widget state for pages that are not shown, so no stale selection survives.
    test.switch_page("app_pages/overview.py").run()
    period = overview.call_args.args[1]
    assert (period.start, period.end) == (datetime(2025, 1, 1), datetime(2025, 2, 1))
    assert any(
        c.value.startswith("Applied filters · 01 Jan–31 Jan 2025") for c in test.caption
    )


def test_planned_page_is_labelled_unavailable_and_opens_no_connection(app):
    test, *_ = app
    # The two planned workspaces share this script; the browser check covers each URL.
    test.switch_page("app_pages/planned.py").run()
    assert not test.exception  # psycopg.connect is patched to fail if called
    planned = [p for p in PAGES if not p.script]
    assert [t.value for t in test.title] == [planned[0].title]
    body = " ".join(m.value for m in test.markdown)
    assert "Not available yet" in body
    caption = " ".join(c.value for c in test.caption)
    assert "runs no queries" in caption
    assert "Executive Overview, Geographic Intelligence, Data Quality" in caption
    assert [p.slug for p in planned] == ["trips", "documents"]


def test_responsive_rules_are_local_and_only_change_layout():
    from app.frontend import layout

    css = layout.RESPONSIVE_CSS.lower()
    for forbidden in ("http", "@import", "url(", "<script", "javascript"):
        assert forbidden not in css, forbidden
    # Columns stack by content width; the scroll hint appears only in that layout.
    assert "@container (max-width: 720px)" in css
    assert ".ia-table-hint { display: none;" in css
    assert ".ia-table-hint { display: block; }" in css


class _TrackedConnection:
    """Records open and close like psycopg's connection context manager."""

    def __init__(self, ledger):
        self.ledger = ledger

    def __enter__(self):
        with self.ledger["lock"]:
            self.ledger["open"] += 1
            self.ledger["peak"] = max(self.ledger["peak"], self.ledger["open"])
            self.ledger["opened"] += 1
        return self

    def __exit__(self, *exc):
        with self.ledger["lock"]:
            self.ledger["open"] -= 1
            self.ledger["closed"] += 1
        return False


@pytest.mark.parametrize("fail", [None, "borough_flows"])
def test_connections_are_bounded_and_always_closed(monkeypatch, tmp_path, fail):
    import time

    ledger = {"lock": threading.Lock(), "open": 0, "peak": 0, "opened": 0, "closed": 0}
    monkeypatch.setattr(data.psycopg, "connect", lambda **_: _TrackedConnection(ledger))

    def query(connection, name, *args, **kwargs):
        time.sleep(0.05)  # hold the connection so concurrent use is observable
        if name == fail:
            raise psycopg.errors.QueryCanceled(
                "canceling statement due to statement timeout"
            )
        return []

    monkeypatch.setattr(data, "run_query", query)
    jobs = {
        f"q{i}": (fail or "ok" if i == 0 else f"ok{i}", JANUARY, {}) for i in range(9)
    }
    for _ in range(3):  # repeated refreshes must not accumulate connections
        if fail:
            with pytest.raises(data.DashboardDataError):
                data.run_parallel(reader(tmp_path), jobs)
        else:
            assert len(data.run_parallel(reader(tmp_path), jobs)) == 9
    assert ledger["open"] == 0
    assert ledger["closed"] == ledger["opened"] > 0
    assert 1 < ledger["peak"] <= data.MAX_PARALLEL_QUERIES


def test_cached_results_hold_no_reader_settings(monkeypatch, tmp_path, clear_caches):
    config = reader(tmp_path)
    monkeypatch.setattr(data, "load_dashboard", lambda *_: overview_snapshot())
    monkeypatch.setattr(
        data, "load_batches", lambda *_: quality.parse_batches([batch_row()])
    )
    for cached in (
        components.get_dashboard(config, JANUARY, None),
        quality_components.get_batches(config),
    ):
        text = repr(cached)
        assert str(config.passfile) not in text and ".pgpass" not in text
        assert "ReaderSettings" not in text
