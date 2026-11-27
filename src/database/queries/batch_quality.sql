-- Batch lineage and persisted quality aggregates, newest source month first.
-- The shared scope above is not referenced, so no trip rows are read.
SELECT dataset, source_month, source_filename,
       raw_sha256, validated_sha256, quality_report_sha256,
       validation_policy_version, pipeline_version, identity_version,
       source_row_count, loaded_row_count, loaded_at,
       before_count, within_count, after_count, unusable_count,
       quality_flags, quality_categories, kpi_eligibility,
       reconciliation_difference, validated_at_utc, reconciled_at
FROM reporting.batch_quality
ORDER BY source_month DESC
LIMIT %(limit)s
