"""Load generated Parquet datasets and display PySpark sales analytics."""

import logging
from collections.abc import Callable
from time import perf_counter

from pyspark.sql import DataFrame, SparkSession

from src import config
from src.spark_analytics import SalesAnalytics

logger = logging.getLogger(__name__)


def _load_parquet_timed(
    analytics: SalesAnalytics, dataset_name: str
) -> DataFrame:
    """Load one raw Parquet dataset and print the load-call duration."""
    path = config.RAW_DATA_DIR / f"{dataset_name}.parquet"
    started_at = perf_counter()
    try:
        return analytics.load_parquet(path)
    finally:
        print(
            f"Load {dataset_name}.parquet execution time: "
            f"{perf_counter() - started_at:.2f} seconds"
        )


def _show_timed(
    operation_name: str,
    operation: Callable[[], DataFrame],
) -> None:
    """Run an analytics operation, display its DataFrame, and print elapsed time."""
    started_at = perf_counter()
    try:
        operation().show(truncate=False)
    finally:
        print(
            f"{operation_name} execution time: "
            f"{perf_counter() - started_at:.2f} seconds"
        )


def main() -> None:
    """Load all source Parquet files, show each analysis, then stop Spark."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    analytics = SalesAnalytics()
    spark: SparkSession = analytics.create_spark_session()

    try:
        dataframes = {
            dataset_name: _load_parquet_timed(analytics, dataset_name)
            for dataset_name in ("customers", "products", "orders")
        }
        logger.info(
            "Loaded customer data with %d columns",
            len(dataframes["customers"].columns),
        )
        orders_df = dataframes["orders"]
        products_df = dataframes["products"]

        _show_timed(
            "Top customers",
            lambda: analytics.top_customers_by_revenue(orders_df, products_df),
        )
        _show_timed(
            "Sales by category",
            lambda: analytics.sales_by_category(orders_df, products_df),
        )
        _show_timed(
            "Monthly trends",
            lambda: analytics.monthly_trends(orders_df, products_df),
        )
    finally:
        spark.stop()
        logger.info("Stopped Spark session")


if __name__ == "__main__":
    main()
