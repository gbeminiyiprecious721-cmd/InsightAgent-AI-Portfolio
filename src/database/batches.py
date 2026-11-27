"""Register a monthly batch inside the caller's load transaction."""

from dataclasses import dataclass
from datetime import date

import psycopg
from psycopg.pq import TransactionStatus


@dataclass(frozen=True)
class BatchMetadata:
    """Identity and provenance of an already reconciled input bundle."""

    dataset: str
    source_month: date
    source_filename: str
    raw_sha256: str
    validated_sha256: str
    quality_report_sha256: str
    validation_policy_version: str
    pipeline_version: str
    identity_version: str
    row_count: int


class BatchConflict(ValueError):
    """An accepted month or raw file conflicts with the requested batch."""


def register_batch(
    connection: psycopg.Connection, batch: BatchMetadata
) -> tuple[int, bool]:
    """Return the batch ID and whether it was inserted in this transaction."""
    if connection.info.transaction_status != TransactionStatus.INTRANS:
        raise ValueError(
            "Register the batch inside the transaction that writes its rows."
        )

    record = connection.execute(
        """
        INSERT INTO taxi.ingestion_batch (
            dataset, source_month, source_filename, raw_sha256, validated_sha256,
            quality_report_sha256, validation_policy_version, pipeline_version,
            identity_version, source_row_count, loaded_row_count
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT DO NOTHING
        RETURNING batch_id
        """,
        (
            batch.dataset,
            batch.source_month,
            batch.source_filename,
            batch.raw_sha256,
            batch.validated_sha256,
            batch.quality_report_sha256,
            batch.validation_policy_version,
            batch.pipeline_version,
            batch.identity_version,
            batch.row_count,
            batch.row_count,
        ),
    ).fetchone()
    if record is not None:
        return record[0], True

    # The unique keys serialize concurrent writes. Under READ COMMITTED this
    # second statement sees the accepted row, including a just-committed winner.
    existing = connection.execute(
        """
        SELECT batch_id, source_month, raw_sha256, validation_policy_version,
               identity_version, source_row_count, loaded_row_count
        FROM taxi.ingestion_batch
        WHERE dataset = %s AND (source_month = %s OR raw_sha256 = %s)
        """,
        (batch.dataset, batch.source_month, batch.raw_sha256),
    ).fetchall()
    identity = (
        batch.source_month,
        batch.raw_sha256,
        batch.validation_policy_version,
        batch.identity_version,
        batch.row_count,
        batch.row_count,
    )
    if len(existing) == 1 and existing[0][1:] == identity:
        return existing[0][0], False

    accepted = ", ".join(
        f"{month} ({raw_hash}, policy {policy}, identity {version})"
        for _, month, raw_hash, policy, version, _, _ in existing
    )
    raise BatchConflict(
        f"Batch conflict for {batch.dataset} {batch.source_month} "
        f"({batch.raw_sha256}, policy {batch.validation_policy_version}, "
        f"identity {batch.identity_version}); accepted: {accepted or 'unavailable'}."
    )
