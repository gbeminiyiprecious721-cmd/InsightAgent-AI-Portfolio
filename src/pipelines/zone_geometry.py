"""Convert the official TLC taxi-zone shapefile into validated longitude/latitude GeoJSON.

Run once after downloading the archive. It needs the optional packages listed in
``requirements-geo.txt``; the Streamlit dashboard only reads the prepared output.

    .venv/bin/python -m src.pipelines.zone_geometry \\
        --archive data/raw/reference/taxi_zones.zip \\
        --lookup data/raw/reference/taxi_zone_lookup.csv \\
        --output-dir data/processed/reference/taxi_zones \\
        --retrieved 2026-11-23
"""

import argparse
import hashlib
import io
import json
import os
import struct
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import pyproj
import shapefile

from src.database.zones import OFFICIAL_ZONE_COUNT, OFFICIAL_ZONE_SHA256, read_lookup
from src.pipelines.zone_geojson import (
    GeometryError,
    polygons_of,
    signed_area,
    validate_collection,
    validate_polygon,
)

SOURCE_PAGE = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
SOURCE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
# Reviewed archive retrieved on 2026-11-23 (server Last-Modified 2026-02-19).
OFFICIAL_ARCHIVE_SHA256 = (
    "f6d711917bb4340f8f644d5366c51665489eb2d426dd1a4a55677721ae5adf17"
)
SOURCE_EPSG = 2263  # NAD83 / New York Long Island (US survey feet)
TARGET_EPSG = 4326  # WGS 84 longitude/latitude, as required by RFC 7946 GeoJSON
# Official lookup IDs that describe non-geographic locations and have no polygon.
EXPECTED_WITHOUT_GEOMETRY = frozenset({264, 265})
# Numeric precision of about 1 cm, chosen to keep every ring valid: six decimals
# (about 0.1 m) folded a sub-metre spike in zone 252 onto itself. This is not
# positional accuracy. PROJ's NAD83 to WGS 84 step is rated at about 4 m, and the
# source digitising accuracy is unpublished. Rounding only; no simplification.
COORDINATE_DECIMALS = 7
REQUIRED_PARTS = ("shp", "shx", "dbf", "prj")
GEOJSON_NAME = "taxi_zones.geojson"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class ZoneShape:
    location_id: int
    zone: str
    borough: str
    polygons: list[list[list[list[float]]]]  # planar source coordinates


@dataclass(frozen=True)
class SourceArchive:
    sha256: str
    epsg: int
    zones: list[ZoneShape]


def _dedupe(ring: list) -> list[list[float]]:
    """Drop repeated consecutive positions; this does not change the shape."""
    kept = [list(ring[0])]
    for position in ring[1:]:
        if list(position) != kept[-1]:
            kept.append(list(position))
    return kept


def read_archive(path: Path, expected_sha256: str | None = None) -> SourceArchive:
    """Read one polygon shapefile from a zip in memory, without extracting it."""
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise GeometryError(
            "Taxi-zone archive checksum does not match the approved value."
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise GeometryError("The taxi-zone archive is not a valid zip file.") from exc
    with archive:
        stems = {
            str(PurePosixPath(name).with_suffix(""))
            for name in archive.namelist()
            if name.lower().endswith(".shp")
        }
        if not stems:
            raise GeometryError("The shapefile is missing its .shp part.")
        if len(stems) > 1:
            raise GeometryError("Expected exactly one shapefile in the archive.")
        stem = stems.pop()
        members = {name.lower(): name for name in archive.namelist()}
        parts = {}
        for extension in REQUIRED_PARTS:
            name = members.get(f"{stem}.{extension}".lower())
            if name is None:
                raise GeometryError(f"The shapefile is missing its .{extension} part.")
            parts[extension] = archive.read(name)

    try:
        crs = pyproj.CRS.from_wkt(parts["prj"].decode("utf-8"))
    except (pyproj.exceptions.CRSError, UnicodeDecodeError) as exc:
        raise GeometryError("The shapefile projection file is unreadable.") from exc
    epsg = crs.to_epsg(min_confidence=70)
    if epsg != SOURCE_EPSG:
        raise GeometryError(
            f"Expected source CRS EPSG:{SOURCE_EPSG}, found {epsg or crs.name}."
        )

    try:
        reader = shapefile.Reader(
            shp=io.BytesIO(parts["shp"]),
            shx=io.BytesIO(parts["shx"]),
            dbf=io.BytesIO(parts["dbf"]),
            encoding="utf-8",
        )
        fields = {field.name for field in reader.fields}
        if not {"LocationID", "zone", "borough"} <= fields:
            raise GeometryError("The shapefile lacks LocationID, zone or borough.")
        if reader.shapeType != shapefile.POLYGON:
            raise GeometryError("Expected a 2D polygon shapefile.")
        zones = []
        for item in reader.iterShapeRecords():
            location = item.record["LocationID"]
            if type(location) is not int:
                raise GeometryError("Every shape needs an integer LocationID.")
            if item.shape.shapeType != shapefile.POLYGON or not item.shape.points:
                raise GeometryError(f"Zone {location} has no polygon geometry.")
            polygons = [
                [_dedupe(ring) for ring in polygon]
                for polygon in polygons_of(item.shape.__geo_interface__)
            ]
            zones.append(
                ZoneShape(
                    location, item.record["zone"], item.record["borough"], polygons
                )
            )
    except GeometryError:
        raise
    except (
        shapefile.ShapefileException,
        struct.error,
        ValueError,
        IndexError,
        UnicodeDecodeError,
    ) as exc:
        # Truncated or corrupt binary parts surface as these errors inside pyshp.
        raise GeometryError("The shapefile could not be read.") from exc
    return SourceArchive(digest, epsg, zones)


def check_zones(
    zones: list[ZoneShape], lookup: dict[int, tuple[str, str]]
) -> list[int]:
    """Reconcile shapes with the lookup and planar validity; return IDs lacking shapes."""
    seen: set[int] = set()
    for shape in zones:
        if shape.location_id in seen:
            raise GeometryError(f"Duplicate geometry for zone {shape.location_id}.")
        if shape.location_id not in lookup:
            raise GeometryError(
                f"Zone {shape.location_id} is not in the official lookup."
            )
        if (shape.zone, shape.borough) != lookup[shape.location_id]:
            raise GeometryError(
                f"Zone {shape.location_id} labels differ from the lookup."
            )
        seen.add(shape.location_id)
        for polygon in shape.polygons:
            validate_polygon(polygon, label=f"Zone {shape.location_id}")
    missing = sorted(set(lookup) - seen)
    return missing


def _orient(ring: list[list[float]], exterior: bool) -> list[list[float]]:
    counter_clockwise = signed_area(ring) > 0
    return ring if counter_clockwise == exterior else ring[::-1]


def _transformer() -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(SOURCE_EPSG, TARGET_EPSG, always_xy=True)


def to_feature_collection(zones: list[ZoneShape]) -> dict[str, Any]:
    """Project to WGS 84, round, and orient rings following RFC 7946."""
    transformer = _transformer()
    features = []
    for shape in sorted(zones, key=lambda zone: zone.location_id):
        polygons = []
        for polygon in shape.polygons:
            rings = []
            for index, ring in enumerate(polygon):
                xs, ys = zip(*ring, strict=True)
                lons, lats = transformer.transform(xs, ys, errcheck=True)
                projected = _dedupe(
                    [
                        [
                            round(lon, COORDINATE_DECIMALS),
                            round(lat, COORDINATE_DECIMALS),
                        ]
                        for lon, lat in zip(lons, lats, strict=True)
                    ]
                )
                rings.append(_orient(projected, exterior=index == 0))
            polygons.append(rings)
        geometry = (
            {"type": "Polygon", "coordinates": polygons[0]}
            if len(polygons) == 1
            else {"type": "MultiPolygon", "coordinates": polygons}
        )
        features.append(
            {
                "type": "Feature",
                "id": shape.location_id,
                "properties": {
                    "location_id": shape.location_id,
                    "zone": shape.zone,
                    "borough": shape.borough,
                },
                "geometry": geometry,
            }
        )
    return {"type": "FeatureCollection", "features": features}


def encode(collection: dict[str, Any]) -> bytes:
    """Serialise deterministically so identical inputs give identical bytes."""
    return (
        json.dumps(collection, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("ascii")


def _write_atomic(path: Path, payload: bytes) -> None:
    staging = path.with_name(f".{path.name}.tmp")
    staging.write_bytes(payload)
    os.replace(staging, path)


def prepare(
    archive: Path,
    lookup_csv: Path,
    output_dir: Path,
    retrieved: date,
    *,
    archive_sha256: str | None = OFFICIAL_ARCHIVE_SHA256,
    lookup_sha256: str | None = OFFICIAL_ZONE_SHA256,
    expected_without_geometry: frozenset[int] = EXPECTED_WITHOUT_GEOMETRY,
    zone_count: int = OFFICIAL_ZONE_COUNT,
) -> dict[str, Any]:
    """Validate the source, write GeoJSON plus a manifest, and return the manifest."""
    lookup_digest, rows = read_lookup(lookup_csv, zone_count)
    if lookup_sha256 is not None and lookup_digest != lookup_sha256:
        raise GeometryError("Zone lookup checksum does not match the approved value.")
    labels = {location: (zone, borough) for location, borough, zone, _ in rows}
    source = read_archive(archive, archive_sha256)
    missing = check_zones(source.zones, labels)
    if set(missing) != expected_without_geometry:
        raise GeometryError(
            f"Zones without geometry {missing} differ from the reviewed set "
            f"{sorted(expected_without_geometry)}."
        )
    collection = to_feature_collection(source.zones)
    mapped = validate_collection(collection, labels)
    payload = encode(collection)
    manifest = {
        "source_page": SOURCE_PAGE,
        "source_url": SOURCE_URL,
        "retrieved": retrieved.isoformat(),
        "archive_sha256": source.sha256,
        "lookup_sha256": lookup_digest,
        "source_crs": f"EPSG:{source.epsg}",
        "output_crs": f"EPSG:{TARGET_EPSG}",
        "coordinate_decimals": COORDINATE_DECIMALS,
        "transformer": f"pyproj {pyproj.__version__}, PROJ {pyproj.proj_version_str}",
        # Record the exact datum operation and PROJ's accuracy estimate (metres).
        "transformation": _transformer().description,
        "transformation_accuracy_m": _transformer().accuracy,
        "feature_count": len(mapped),
        "zones_without_geometry": [
            {
                "location_id": location,
                "zone": labels[location][0],
                "borough": labels[location][1],
            }
            for location in missing
        ],
        "geojson_sha256": hashlib.sha256(payload).hexdigest(),
        "geojson_bytes": len(payload),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(output_dir / GEOJSON_NAME, payload)
    _write_atomic(
        output_dir / MANIFEST_NAME,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--retrieved", type=date.fromisoformat, required=True, help="YYYY-MM-DD"
    )
    args = parser.parse_args()
    try:
        manifest = prepare(args.archive, args.lookup, args.output_dir, args.retrieved)
    except (GeometryError, ValueError, OSError) as exc:
        parser.exit(1, f"Zone geometry preparation failed: {exc}\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
