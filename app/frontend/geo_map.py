"""Load the prepared official taxi-zone map only after verifying it."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.frontend.geography import ZoneInfo
from src.pipelines.zone_geojson import GeometryError, validate_collection

MAP_DIR = Path(__file__).resolve().parents[2] / "data/processed/reference/taxi_zones"
PREPARE_HINT = (
    "Prepare it with `python -m src.pipelines.zone_geometry` "
    "(see the dashboard guide)."
)


class MapUnavailable(RuntimeError):
    """The map cannot be shown; the message is safe to display."""


@dataclass(frozen=True)
class ZoneMap:
    collection: dict[str, Any]
    mapped_ids: frozenset[int]
    manifest: dict[str, Any]


def load_zone_map(
    reference: Mapping[int, ZoneInfo], directory: Path = MAP_DIR
) -> ZoneMap:
    """Check the manifest checksum, then validate geometry and labels against the reader."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        payload = (directory / "taxi_zones.geojson").read_bytes()
    except FileNotFoundError:
        raise MapUnavailable(
            f"The official zone map has not been prepared. {PREPARE_HINT}"
        ) from None
    except (OSError, ValueError):
        raise MapUnavailable("The prepared zone map files could not be read.") from None
    if hashlib.sha256(payload).hexdigest() != manifest.get("geojson_sha256"):
        raise MapUnavailable(
            "The prepared zone map does not match its manifest checksum."
        )
    labels = {key: (info.zone, info.borough) for key, info in reference.items()}
    try:
        collection = json.loads(payload)
        mapped = validate_collection(collection, labels)
    except (ValueError, GeometryError, AttributeError, TypeError):
        raise MapUnavailable(
            "The prepared zone map failed validation against the official lookup."
        ) from None
    return ZoneMap(collection, frozenset(mapped), manifest)
