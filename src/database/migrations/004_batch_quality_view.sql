-- Publish one row per accepted monthly batch: lineage and the persisted Stage 2.6
-- quality aggregates. No trip rows, internal batch IDs or execution environment details.
-- JSON fields are selected by key without casts, so a missing or unexpected report
-- field becomes NULL for the application to report rather than failing the view.
-- The LEFT JOIN keeps a batch visible when its quality report is absent.
CREATE VIEW reporting.batch_quality AS
SELECT b.dataset,
       b.source_month,
       b.source_filename,
       b.raw_sha256,
       b.validated_sha256,
       b.quality_report_sha256,
       b.validation_policy_version,
       b.pipeline_version,
       b.identity_version,
       b.source_row_count,
       b.loaded_row_count,
       b.loaded_at,
       q.before_count,
       q.within_count,
       q.after_count,
       q.unusable_count,
       q.source_report -> 'quality_flags' AS quality_flags,
       q.source_report -> 'quality_categories' AS quality_categories,
       q.source_report -> 'kpi_eligibility' AS kpi_eligibility,
       q.source_report -> 'reconciliation_difference' AS reconciliation_difference,
       q.source_report -> 'execution' ->> 'generated_at_utc' AS validated_at_utc,
       q.reconciled_at
FROM taxi.ingestion_batch AS b
LEFT JOIN taxi.batch_quality_report AS q USING (batch_id)
WHERE b.dataset = 'yellow_taxi';

REVOKE ALL ON reporting.batch_quality FROM PUBLIC;
