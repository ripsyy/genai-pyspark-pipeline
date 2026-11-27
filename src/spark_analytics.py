"""Analyze synthetic e-commerce Parquet data with PySpark."""

import logging
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql.functions import (
    col,
    date_format,
    desc,
    lag,
    lit,
    sum as spark_sum,
    to_date,
    when,
)

from src import config

logger = logging.getLogger(__name__)


class SalesAnalytics:
    """Load e-commerce Parquet data and calculate sales insights."""

    def __init__(self, spark: SparkSession | None = None) -> None:
        """Initialize analytics with an optional existing Spark session."""
        self.spark = spark

    def create_spark_session(self, app_name: str = "SalesAnalytics") -> SparkSession:
        """Create a local Spark session configured for 4 GB memory and Kryo."""
        logger.info("Starting Spark application %s", app_name)
        spark = (
            SparkSession.builder.appName(app_name)
            .master("local[*]")
            .config("spark.driver.memory", "4g")
            .config("spark.executor.memory", "4g")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )
        self.spark = spark
        return spark

    def load_parquet(self, path: str | Path) -> DataFrame:
        """Load a Parquet file or directory using this instance's Spark session."""
        if self.spark is None:
            raise RuntimeError(
                "No Spark session is available; call create_spark_session first"
            )
        logger.info("Loading Parquet data from %s", path)
        return self.spark.read.parquet(str(path))

    @staticmethod
    def _orders_with_revenue(
        orders_df: DataFrame, products_df: DataFrame
    ) -> DataFrame:
        """Join orders to product details and derive line-item revenue."""
        product_details = products_df.select("product_id", "category", "price")
        return (
            orders_df.join(product_details, on="product_id", how="inner")
            .withColumn("revenue", col("quantity") * col("price"))
        )

    def top_customers_by_revenue(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
        n: int = 10,
    ) -> DataFrame:
        """Return the top N customers ranked by total order-line revenue."""
        if n < 1:
            raise ValueError("n must be at least 1")
        order_details = self._orders_with_revenue(orders_df, products_df)
        return (
            order_details.groupBy("customer_id")
            .agg(spark_sum("revenue").alias("total_revenue"))
            .orderBy(desc("total_revenue"))
            .limit(n)
        )

    def sales_by_category(
        self, orders_df: DataFrame, products_df: DataFrame
    ) -> DataFrame:
        """Return revenue and units sold grouped by product category."""
        order_details = self._orders_with_revenue(orders_df, products_df)
        return (
            order_details.groupBy("category")
            .agg(
                spark_sum("revenue").alias("revenue"),
                spark_sum("quantity").alias("units_sold"),
            )
            .orderBy(desc("revenue"))
        )

    def monthly_trends(
        self, orders_df: DataFrame, products_df: DataFrame
    ) -> DataFrame:
        """Return monthly revenue and growth percentage versus the prior month."""
        order_details = self._orders_with_revenue(orders_df, products_df)
        monthly_revenue = (
            order_details.withColumn(
                "month", date_format(to_date(col("order_date")), "yyyy-MM")
            )
            .groupBy("month")
            .agg(spark_sum("revenue").alias("revenue"))
        )
        month_window = Window.orderBy(col("month"))
        with_previous_month = monthly_revenue.withColumn(
            "previous_month_revenue",
            lag("revenue").over(month_window),
        )
        previous_revenue = col("previous_month_revenue")
        return (
            with_previous_month.withColumn(
                "revenue_growth_pct",
                when(
                    previous_revenue.isNull() | (previous_revenue == 0),
                    lit(None).cast("double"),
                ).otherwise(
                    (col("revenue") - previous_revenue) / previous_revenue * 100
                ),
            )
            .orderBy("month")
        )


def create_spark_session(app_name: str = "SalesAnalytics") -> SparkSession:
    """Create a configured Spark session for callers using the legacy function API."""
    return SalesAnalytics().create_spark_session(app_name)


def main() -> None:
    """Run all three analytics and save their results under the processed data path."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    analytics = SalesAnalytics()
    spark = analytics.create_spark_session()
    try:
        orders_df = analytics.load_parquet(config.RAW_DATA_DIR / "orders.parquet")
        products_df = analytics.load_parquet(config.RAW_DATA_DIR / "products.parquet")
        results = {
            "top_customers": analytics.top_customers_by_revenue(
                orders_df, products_df
            ),
            "sales_by_category": analytics.sales_by_category(
                orders_df, products_df
            ),
            "monthly_trends": analytics.monthly_trends(orders_df, products_df),
        }
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name, result in results.items():
            destination = config.PROCESSED_DATA_DIR / name
            logger.info("Writing %s analytics to %s", name, destination)
            (
                result.write.mode("overwrite")
                .option("header", True)
                .csv(str(destination))
            )
    finally:
        spark.stop()
        logger.info("Stopped Spark session")


if __name__ == "__main__":
    main()
