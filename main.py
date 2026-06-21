"""A self-contained ETL example: cumulative counts -> daily new value increases.
Generalised to work with any similarly shaped dataset (entity + date + a
cumulative value column) via PipelineConfig.

Requires:  pyspark, pandas, pyarrow
"""
import json
import logging
import time
from dataclasses import dataclass, field
from functools import wraps

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.window import Window

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("etl")


# --------------------------------------------------------------------------- #
# Config: maps the supplied dataset's actual column names onto the
# canonical roles the pipeline logic understands (entity / date / value).
# Everything below this point -- validation, transform, load -- only ever
# refers to the canonical names ("entity", "date", "value").
# --------------------------------------------------------------------------- #
@dataclass
class PipelineConfig:
    input_path: str
    output_path: str
    quarantine_path: str

    # Source column names as they actually appear in the raw data
    entity_col: str          # e.g. "county", "region", "store_id"
    date_col: str             # e.g. "date", "report_date"
    value_col: str            # e.g. "total_cases", "total_revenue", "stock_level"

    # Expected Spark types for the required columns, keyed by SOURCE name
    expected_types: dict = field(default_factory=dict)

    @property
    def required_columns(self):
        return {self.entity_col, self.date_col, self.value_col}


# Example config for the COVID dataset used in this demo. To reuse this
# pipeline for, say, daily store revenue, you'd only change this block
# e.g. entity_col="store_id", value_col="total_revenue" and supply the
# matching input file.

# ----------------------------------------------------------------------------------------------------------------------
# config options, you can change the config to accept different headers from similar data
DEFAULT_CONFIG = PipelineConfig(
    input_path="data/cumulativeconfirmedcovidcases.json",
    output_path="output/daily_new_cases",
    quarantine_path="output/quarantined_records",
    entity_col="Entity",
    date_col="Day",
    value_col="Total confirmed cases of COVID-19",
    expected_types={
        "county": T.StringType(),
        "date": T.StringType(),
        "total_cases": T.LongType(),
    },
)
# DEFAULT_CONFIG = PipelineConfig(
#     input_path="data/cases.json",
#     output_path="output/daily_new_cases",
#     quarantine_path="output/quarantined_records",
#     entity_col="county",
#     date_col="date",
#     value_col="total_cases",
#     expected_types={
#         "county": T.StringType(),
#         "date": T.StringType(),
#         "total_cases": T.LongType(),
#     },
# )



# --------------------------------------------------------------------------- #
# [SCALE] Retry wrapper for transient failures (network blips, locked files,
# a database that's mid-failover).
# --------------------------------------------------------------------------- #
def retry(times=3, delay_seconds=2):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - intentional broad catch for demo
                    last_exc = exc
                    log.warning("Attempt %s/%s for %s failed: %s", attempt, times, fn.__name__, exc)
                    if attempt < times:
                        time.sleep(delay_seconds)
            log.error("All %s attempts failed for %s", times, fn.__name__)
            raise last_exc
        return wrapper
    return decorator


# --------------------------------------------------------------------------- #
# EXTRACT
# --------------------------------------------------------------------------- #
@retry(times=3)
def extract(spark, config: PipelineConfig):
    """Load raw JSON. In a real pipeline this would be S3/Kafka/a source DB;
    swapping the source is just swapping this function -- the rest of the
    pipeline doesn't care where the data came from.

    Renames the configured entity/date/value columns to
    canonical names ("entity", "date", "value") right here, at the boundary.
    Every function after this point works only in canonical names -- it has
    no idea the source called them "county" or "store_id" or anything else.
    """
    log.info("Extracting from %s", config.input_path)
    df = spark.read.option("multiLine", "true").json(config.input_path)
    log.info("Extracted %s raw records", df.count())

    rename_map = {config.entity_col: "entity", config.date_col: "date", config.value_col: "value"}
    for source_name, canonical_name in rename_map.items():
        if source_name in df.columns:
            df = df.withColumnRenamed(source_name, canonical_name)
    return df


# --------------------------------------------------------------------------- #
# [VALIDATION] Schema + data-quality checks
# --------------------------------------------------------------------------- #
CANONICAL_REQUIRED_COLUMNS = {"entity", "date", "value"}


def validate_schema(df, config: PipelineConfig):
    """Fail fast and loud if the *required* columns are missing or mistyped.
    This is the difference between an error surfacing here, with a clear
    message, vs. three stages downstream.

    Note this only checks for required columns -- it does NOT reject the
    DataFrame for having *extra* columns. See handle_optional_fields() below
    for that.

    Runs against the canonical column names (post-rename in
    extract()), so this function never needs to know the source dataset's
    original headers -- only config.expected_types, keyed by source name, is
    dataset-specific.
    """
    actual_columns = set(df.columns)
    missing = CANONICAL_REQUIRED_COLUMNS - actual_columns
    if missing:
        raise ValueError(
            f"Schema validation failed: missing required columns {missing} "
            f"(expected source columns {config.required_columns}, check PipelineConfig)"
        )

    # expected_types is keyed by the *source* column name in config, so map
    # it onto canonical names the same way extract() does, for comparison.
    source_to_canonical = {config.entity_col: "entity", config.date_col: "date", config.value_col: "value"}
    actual_types = {f.name: f.dataType for f in df.schema.fields}
    for source_name, expected_type in config.expected_types.items():
        canonical_name = source_to_canonical.get(source_name)
        if canonical_name in actual_types and not isinstance(actual_types[canonical_name], type(expected_type)):
            raise ValueError(
                f"Schema validation failed: column '{source_name}' expected {expected_type}, "
                f"got {actual_types[canonical_name]}"
            )

    log.info("Schema validation passed")
    return df


def handle_optional_fields(df):
    """New, unplanned fields (e.g. a column showing up
    mid-stream because the upstream source added one) shouldn't break the
    pipeline. Spark's JSON reader already merges them into the inferred
    schema automatically. We just log when we see a column we didn't design
    for, rather than silently ignoring it or silently crashing.
    This check is dataset-agnostic by construction: it
    just diffs against the canonical required set, no config needed."""
    unexpected = set(df.columns) - CANONICAL_REQUIRED_COLUMNS
    if unexpected:
        log.info("New/optional columns detected since pipeline was designed: %s "
                  "(passed through, not used in this transform)", unexpected)
    return df


def quarantine_bad_records(df, config: PipelineConfig):
    """Split records with nulls in required fields out of the
    main flow instead of either crashing the job or silently dropping data.
    Quarantined records get written somewhere a human/alert can pick them up;
    everything else proceeds through the pipeline."""
    is_bad = F.col("value").isNull() | F.col("entity").isNull() | F.col("date").isNull()
    bad_df = df.filter(is_bad)
    good_df = df.filter(~is_bad)

    bad_count = bad_df.count()
    if bad_count > 0:
        log.warning("Quarantining %s record(s) with missing required values", bad_count)
        # Written via plain Python rather than df.write.json() -- the Spark/Hadoop
        # file-commit path requires winutils.exe on Windows, which is an extra
        # native-binary dependency we don't need just to write a small side-output
        # of quarantined rows. collect() is fine here because by definition this
        # is the small "bad data" subset, not the main dataset.
        import os
        os.makedirs(config.quarantine_path, exist_ok=True)
        with open(f"{config.quarantine_path}/quarantined.json", "w") as f:
            json.dump([row.asDict() for row in bad_df.collect()], f, indent=2, default=str)
        # In production: this is also where you'd push a metric/alert
        # (e.g. CloudWatch, PagerDuty) if bad_count exceeds some threshold --
        # a handful of bad records might be normal upstream noise; a sudden
        # spike usually means the source pipeline broke.

    return good_df


# --------------------------------------------------------------------------- #
# [TRANSFORM] Core transformation: cumulative -> daily delta
# --------------------------------------------------------------------------- #
def transform(df, config: PipelineConfig):
    """For each entity, compute the day-over-day difference in value.
    Negative diffs (data correction artifacts in the source) are floored to 0.

    This uses Spark's window function (lag) rather than collecting to a
    Python list and looping: this scales to thousands of entities and years of daily
    history without changing a line of this code, because Spark partitions
    the work by entity and executes in parallel across the cluster.

    Works entirely in canonical names (entity/date/value),
    so this function is identical whether the source called them
    county/date/total_cases or store_id/report_date/total_revenue. Output
    columns are renamed back to the source's original names at the end purely
    for readability of the result -- not required for the logic itself.
    """
    df = df.withColumn("date", F.to_date("date"))

    # [SCALE] Partitioning the window by entity is what makes this
    # parallelizable. each entity's running history is independent of every
    # other entity's, so Spark can shuffle once and compute all entities'
    # windows concurrently across executors, rather than processing serially.
    entity_window = Window.partitionBy("entity").orderBy("date")

    df = df.withColumn("prev_value", F.lag("value").over(entity_window))
    df = df.withColumn(
        "new_value",
        F.when(F.col("prev_value").isNull(), F.lit(0))  # first day on record for this entity
         .when(F.col("value") - F.col("prev_value") < 0, F.lit(0))  # data correction
         .otherwise(F.col("value") - F.col("prev_value"))
    )

    result = df.select("entity", "date", "value", "new_value")
    # Rename back to source-meaningful names for the output, e.g.
    # "entity" -> "county", "new_value" -> "new_cases"
    return (result
            .withColumnRenamed("entity", config.entity_col)
            .withColumnRenamed("value", config.value_col)
            .withColumnRenamed("new_value", f"new_{config.value_col}"))


# --------------------------------------------------------------------------- #
# LOAD
# --------------------------------------------------------------------------- #
@retry(times=3)
def load(df, path):
    """Write the result. Swappable for a DB sink (e.g. Redshift COPY, a Mongo
    bulk write) the same way extract() is swappable for a different source --
    the transform logic in the middle never has to know or care.

    Written via pandas/pyarrow rather than df.write.parquet() -- the native
    Spark/Hadoop file-commit path requires a winutils.exe build that exactly
    matches the Hadoop version bundled in this Spark distribution, which is a
    brittle native-binary dependency on Windows in particular. For a dataset
    this size, collecting to the driver and writing with pandas avoids that
    dependency entirely. At real scale, with a result too large to collect to
    a single driver, you'd go back to a distributed writer (or write directly
    to a target like Redshift/S3 via JDBC/connector instead of local parquet).
    """
    log.info("Loading results to %s", path)
    import os
    os.makedirs(path, exist_ok=True)
    pdf = df.toPandas()
    pdf.to_parquet(f"{path}/result.parquet", index=False)
    log.info("Load complete (%s rows)", len(pdf))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_pipeline(config: PipelineConfig = DEFAULT_CONFIG):
    spark = SparkSession.builder.appName("delta-etl").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        raw_df = extract(spark, config)
        raw_df = validate_schema(raw_df, config)
        raw_df = handle_optional_fields(raw_df)
        clean_df = quarantine_bad_records(raw_df, config)
        result_df = transform(clean_df, config)

        log.info("Transformed result:")
        result_df.orderBy(config.entity_col, config.date_col).show(truncate=False)

        load(result_df, config.output_path)

    except ValueError as schema_err:
        # [SCHEMA EVOLUTION / ERRORS] A required-field schema break stops the
        # run cleanly with a clear message, instead of partial/corrupt output.
        log.error("Pipeline halted due to schema validation failure: %s", schema_err)
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    run_pipeline()
