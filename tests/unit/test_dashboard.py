"""Verify dashboard configuration, query boundaries, and Streamlit states."""

from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import psycopg
import pytest
from streamlit.testing.v1 import AppTest

from app.frontend import components, data
from app.frontend.config import DashboardConfigError, ReaderSettings
from app.frontend.navigation import PAGES
from app.frontend.trends import build_trends
from src.database.analytics import ReportingPeriod

ENTRY = Path(__file__).resolve().parents[2] / "app/frontend/dashboard.py"


def settings(tmp_path: Path) -> ReaderSettings:
    passfile = tmp_path / "private-passfile"
    passfile.touch(mode=0o600)
    return ReaderSettings.from_environment({"PGPASSFILE": str(passfile)})


def snapshot(fare: float = -2, tips: float = 0) -> data.DashboardSnapshot:
    period = ReportingPeriod(date(2025, 1, 1))
    return data.DashboardSnapshot(
        data.Overview(3, fare, tips),
        build_trends(
            period,
            3,
            [{"pickup_date": date(2025, 1, 1), "recorded_trips": 3}],
            [{"pickup_hour": 0, "recorded_trips": 3}],
            [{"iso_weekday": 3, "recorded_trips": 3}],
        ),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"PGUSER": "insightagent_loader"},
        {"PGDATABASE": "another_db"},
        {"PGHOST": "localhost"},
        {"PGPORT": "70000"},
        {"PGHOSTADDR": "127.0.0.1"},
        {"PGPASSWORD": "fake-sensitive-fixture"},
    ],
)
def test_configuration_rejects_unsafe_overrides(tmp_path, overrides):
    with pytest.raises(DashboardConfigError, match="reader configuration") as error:
        ReaderSettings.from_environment({"PGPASSFILE": str(tmp_path), **overrides})
    assert all(value not in str(error.value) for value in overrides.values())


def test_reader_adapter_binds_zone_and_uses_named_queries(monkeypatch, tmp_path):
    config = settings(tmp_path)
    assert str(config.passfile) not in repr(config)
    period = ReportingPeriod(date(2025, 1, 1))
    connect = MagicMock()
    # The four trend queries run concurrently, so answer by query name rather than
    # by call order (a list of side effects would hand answers to the wrong query).
    responses = {
        "kpi_summary": [{"recorded_trips": 3, "signed_fare_total": -2}],
        "tips_by_payment": [
            {"signed_recorded_tip_total": None},
            {"signed_recorded_tip_total": 3},
        ],
        "daily_trips": [{"pickup_date": date(2025, 1, 1), "recorded_trips": 3}],
        "hourly_trips": [{"pickup_hour": 0, "recorded_trips": 3}],
        "weekday_trips": [{"iso_weekday": 3, "recorded_trips": 3}],
    }
    named = MagicMock(
        side_effect=lambda connection, name, period, **options: responses[name]
    )
    monkeypatch.setattr(data.psycopg, "connect", connect)
    monkeypatch.setattr(data, "run_query", named)
    assert data.load_dashboard(config, period, 161) == snapshot(tips=3)
    args = connect.call_args.kwargs
    assert args["user"] == "insightagent_reader" and args["dbname"] == "insightagent_ai"
    assert args["require_auth"] == "scram-sha-256" and "password" not in args
    # kpi_summary runs first on its own; the other four run concurrently, so only
    # the set of queries is checked, not their order.
    assert named.call_args_list[0].args[1] == "kpi_summary"
    assert sorted(call.args[1] for call in named.call_args_list) == sorted(responses)
    assert all(call.args[2] == period for call in named.call_args_list)
    assert all(call.kwargs["pickup_zone"] == 161 for call in named.call_args_list)


def test_connection_failure_redacts_details(monkeypatch, tmp_path):
    config = settings(tmp_path)
    monkeypatch.setattr(
        data.psycopg,
        "connect",
        MagicMock(
            side_effect=psycopg.OperationalError("private-db-info or credentials")
        ),
    )
    with pytest.raises(data.DashboardDataError) as error:
        data.load_zones(config, ReportingPeriod(date(2025, 1, 1)))
    assert "credentials" not in str(error.value)
    assert error.value.__suppress_context__


def test_filter_period_uses_inclusive_dates():
    period = data.pickup_period(date(2025, 1, 1), (date(2025, 1, 2), date(2025, 1, 5)))
    assert (period.start, period.end) == (datetime(2025, 1, 2), datetime(2025, 1, 6))
    assert data.pickup_period(date(2025, 1, 1), (date(2025, 1, 2),)) is None
    assert (
        data.pickup_period(date(2025, 1, 1), (date(2025, 1, 2), date(2025, 2, 1)))
        is None
    )


def test_empty_summary_skips_chart_queries(monkeypatch, tmp_path):
    named = MagicMock(return_value=[{"recorded_trips": 0}])
    monkeypatch.setattr(data.psycopg, "connect", MagicMock())
    monkeypatch.setattr(data, "run_query", named)
    assert (
        data.load_dashboard(settings(tmp_path), ReportingPeriod(date(2025, 1, 1)), 199)
        is None
    )
    assert [call.args[1] for call in named.call_args_list] == ["kpi_summary"]


def test_oversized_period_is_rejected_before_connecting(monkeypatch, tmp_path):
    connect = MagicMock()
    monkeypatch.setattr(data.psycopg, "connect", connect)
    period = ReportingPeriod(date(2025, 1, 1), end=datetime(2025, 3, 1))
    with pytest.raises(data.DashboardDataError, match="within the source month"):
        data.load_dashboard(settings(tmp_path), period, None)
    connect.assert_not_called()


def test_navigation_has_four_implemented_pages_and_two_planned_pages():
    assert [page.slug for page in PAGES] == [
        "overview",
        "trips",
        "geography",
        "data-quality",
        "ask-ai",
        "documents",
    ]
    assert [page.slug for page in PAGES if page.script] == [
        "overview",
        "geography",
        "data-quality",
        "ask-ai",
    ]
    assert all(page.description for page in PAGES if not page.script)


def test_dashboard_reports_empty_and_ready_states(monkeypatch, tmp_path):
    config = settings(tmp_path)
    monkeypatch.setattr(
        ReaderSettings, "from_environment", staticmethod(lambda: config)
    )
    monkeypatch.setattr(components, "get_zones", lambda *_: {161: "Midtown Center"})
    monkeypatch.setattr(components, "get_dashboard", lambda *_: snapshot())
    app = AppTest.from_file(str(ENTRY)).run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Recorded trips", "3"),
        ("Signed recorded fares", "-$2.00"),
        ("Signed recorded tips", "$0.00"),
    ]
    monkeypatch.setattr(components, "get_dashboard", lambda *_: None)
    app.run()
    assert not app.metric and not app.get("plotly_chart")
    assert "No recorded trips" in app.info[0].value


def test_dashboard_missing_configuration_is_safe(monkeypatch):
    monkeypatch.delenv("PGPASSFILE", raising=False)
    app = AppTest.from_file(str(ENTRY)).run()
    assert not app.exception and not app.metric
    assert "reader configuration" in app.error[0].value


def test_dashboard_applies_pickup_filters(monkeypatch, tmp_path):
    config = settings(tmp_path)
    monkeypatch.setattr(
        ReaderSettings, "from_environment", staticmethod(lambda: config)
    )
    monkeypatch.setattr(components, "get_zones", lambda *_: {161: "Midtown Center"})
    read = MagicMock(return_value=snapshot(4, 5))
    monkeypatch.setattr(components, "get_dashboard", read)
    app = AppTest.from_file(str(ENTRY)).run()
    app.date_input[0].set_value((date(2025, 1, 2), date(2025, 1, 4)))
    app.selectbox[0].select(161)
    app.button[0].click().run()
    _, period, zone = read.call_args.args
    assert zone == 161
    assert (period.start, period.end) == (datetime(2025, 1, 2), datetime(2025, 1, 5))
    assert len(app.get("plotly_chart")) == 3
    app.button[1].click().run()
    _, period, zone = read.call_args.args
    assert zone is None
    assert (period.start, period.end) == (datetime(2025, 1, 1), datetime(2025, 2, 1))


def test_dashboard_query_failure_shows_retry(monkeypatch, tmp_path):
    config = settings(tmp_path)
    monkeypatch.setattr(
        ReaderSettings, "from_environment", staticmethod(lambda: config)
    )
    monkeypatch.setattr(
        components,
        "get_zones",
        MagicMock(
            side_effect=[
                data.DashboardDataError(
                    "The reporting database is temporarily unavailable."
                ),
                {161: "Midtown Center"},
            ]
        ),
    )
    app = AppTest.from_file(str(ENTRY)).run()
    assert not app.exception and not app.metric
    assert "temporarily unavailable" in app.error[0].value
    assert app.button[0].label == "Retry connection"
    monkeypatch.setattr(components, "get_dashboard", lambda *_: snapshot())
    app.button[0].click().run()
    assert not app.error and len(app.metric) == 3 and len(app.get("plotly_chart")) == 3
