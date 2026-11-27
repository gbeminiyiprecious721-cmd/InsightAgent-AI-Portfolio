"""Dashboard routes and the scope shown to visitors for planned pages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    slug: str
    title: str
    icon: str
    section: str
    description: str | None = None
    script: str | None = None  # live pages name their script; planned pages have none


PAGES = (
    PageSpec(
        "overview",
        "Executive Overview",
        "space_dashboard",
        "Live workspaces",
        script="overview.py",
    ),
    PageSpec(
        "trips",
        "Trip Analytics",
        "timeline",
        "Planned analytics",
        "Explore daily, hourly, and weekday pickup patterns using the approved trip queries.",
    ),
    PageSpec(
        "geography",
        "Geographic Intelligence",
        "map",
        "Live workspaces",
        script="geography.py",
    ),
    PageSpec(
        "data-quality",
        "Data Quality",
        "fact_check",
        "Live workspaces",
        script="quality.py",
    ),
    PageSpec(
        "ask-ai",
        "Ask AI",
        "chat_bubble",
        "Development",
        script="ask_ai.py",
    ),
    PageSpec(
        "documents",
        "Document Intelligence",
        "description",
        "Future modules",
        "Explore TLC source documents with traceable citations.",
    ),
)
