"""Generate synthetic e-commerce data as pandas DataFrames or CSV files."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from src.config import (
    CUSTOMERS_FILENAME,
    DEFAULT_RANDOM_SEED,
    ORDERS_FILENAME,
    PRODUCTS_FILENAME,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

DEFAULT_CUSTOMER_COUNT = 100_000
DEFAULT_PRODUCT_COUNT = 10_000
DEFAULT_ORDER_COUNT = 1_000_000
PRODUCT_CATEGORIES = ("Electronics", "Clothing", "Home", "Sports", "Books")
PARETO_SHAPE = 1.5
ORDER_CHUNK_SIZE = 100_000


class SyntheticDataGenerator:
    """Create reproducible synthetic customers, products, and orders."""

    def __init__(self, seed: int | None = DEFAULT_RANDOM_SEED) -> None:
        """Initialize Faker and NumPy random generators with an optional seed."""
        self._rng = np.random.default_rng(seed)
        self._fake = Faker()
        if seed is not None:
            self._fake.seed_instance(seed)
        self._customers: pd.DataFrame | None = None
        self._products: pd.DataFrame | None = None

    def _random_dates(self, count: int, lookback_days: int) -> pd.DatetimeIndex:
        """Return random dates from the requested number of days up to today."""
        today = np.datetime64("today", "D")
        offsets = self._rng.integers(0, lookback_days + 1, size=count)
        dates = today - np.timedelta64(lookback_days, "D") + offsets.astype(
            "timedelta64[D]"
        )
        return pd.DatetimeIndex(pd.to_datetime(dates))

    def generate_customers(
        self, n_customers: int = DEFAULT_CUSTOMER_COUNT
    ) -> pd.DataFrame:
        """Generate customers with demographic and registration-date fields."""
        if n_customers < 1:
            raise ValueError("n_customers must be at least 1")

        fake_records = [
            (
                self._fake.name(),
                self._fake.email(),
                self._fake.city(),
                self._fake.country(),
            )
            for _ in tqdm(range(n_customers), desc="Generating customers", unit="customer")
        ]
        names, emails, cities, countries = zip(*fake_records)
        ages = np.rint(self._rng.normal(loc=35, scale=12, size=n_customers))
        customers = pd.DataFrame(
            {
                "customer_id": [f"C{index:06d}" for index in range(1, n_customers + 1)],
                "name": names,
                "email": emails,
                "age": np.clip(ages, 18, 100).astype(int),
                "city": cities,
                "country": countries,
                "registration_date": self._random_dates(n_customers, 5 * 365),
            }
        )
        self._customers = customers
        logger.info("Generated %d customers", len(customers))
        return customers

    def generate_products(
        self, n_products: int = DEFAULT_PRODUCT_COUNT
    ) -> pd.DataFrame:
        """Generate products with category, price, inventory, and rating fields."""
        if n_products < 1:
            raise ValueError("n_products must be at least 1")

        names = [
            self._fake.catch_phrase()
            for _ in tqdm(range(n_products), desc="Generating products", unit="product")
        ]
        products = pd.DataFrame(
            {
                "product_id": [f"P{index:06d}" for index in range(1, n_products + 1)],
                "name": names,
                "category": self._rng.choice(PRODUCT_CATEGORIES, size=n_products),
                "price": np.round(self._rng.uniform(10, 500, size=n_products), 2),
                "stock": self._rng.integers(0, 1001, size=n_products),
                "rating": np.round(self._rng.uniform(1, 5, size=n_products), 1),
            }
        )
        self._products = products
        logger.info("Generated %d products", len(products))
        return products

    def generate_orders(
        self,
        n_orders: int = DEFAULT_ORDER_COUNT,
        customers: pd.DataFrame | None = None,
        products: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Generate orders, assigning 80% to 20% of customers with Pareto weights."""
        if n_orders < 0:
            raise ValueError("n_orders cannot be negative")

        customer_data = customers if customers is not None else self._customers
        product_data = products if products is not None else self._products
        if customer_data is None or customer_data.empty:
            raise ValueError("Generate or provide at least one customer before orders")
        if product_data is None or product_data.empty:
            raise ValueError("Generate or provide at least one product before orders")
        if "customer_id" not in customer_data.columns:
            raise ValueError("customers must contain a customer_id column")
        if "product_id" not in product_data.columns:
            raise ValueError("products must contain a product_id column")

        if n_orders == 0:
            return pd.DataFrame(
                columns=[
                    "order_id",
                    "customer_id",
                    "product_id",
                    "quantity",
                    "order_date",
                ]
            )

        customer_ids = customer_data["customer_id"].to_numpy()
        product_ids = product_data["product_id"].to_numpy()
        customer_count = len(customer_ids)
        high_activity_count = min(customer_count, max(1, int(np.ceil(customer_count * 0.2))))
        customer_permutation = self._rng.permutation(customer_ids)
        high_activity_ids = customer_permutation[:high_activity_count]
        regular_activity_ids = customer_permutation[high_activity_count:]
        high_activity_orders = (
            n_orders
            if regular_activity_ids.size == 0
            else int(np.ceil(n_orders * 0.8))
        )

        chunks: list[pd.DataFrame] = []
        with tqdm(total=n_orders, desc="Generating orders", unit="order") as progress:
            for start in range(0, n_orders, ORDER_CHUNK_SIZE):
                chunk_count = min(ORDER_CHUNK_SIZE, n_orders - start)
                high_count = max(
                    0, min(start + chunk_count, high_activity_orders) - start
                )
                regular_count = chunk_count - high_count

                selected_customers = self._sample_pareto(
                    high_activity_ids, high_count
                )
                if regular_count:
                    selected_customers = np.concatenate(
                        (
                            selected_customers,
                            self._sample_pareto(regular_activity_ids, regular_count),
                        )
                    )
                self._rng.shuffle(selected_customers)

                order_ids = np.char.add(
                    "O",
                    np.char.zfill(
                        np.arange(start + 1, start + chunk_count + 1).astype(str), 9
                    ),
                )
                chunks.append(
                    pd.DataFrame(
                        {
                            "order_id": order_ids,
                            "customer_id": selected_customers,
                            "product_id": self._rng.choice(
                                product_ids, size=chunk_count
                            ),
                            "quantity": self._rng.integers(
                                1, 11, size=chunk_count
                            ),
                            "order_date": self._random_dates(chunk_count, 2 * 365),
                        }
                    )
                )
                progress.update(chunk_count)

        orders = pd.concat(chunks, ignore_index=True)
        logger.info("Generated %d orders", len(orders))
        return orders

    def _sample_pareto(self, customer_ids: np.ndarray, count: int) -> np.ndarray:
        """Sample customer IDs using normalized Pareto-distributed weights."""
        if count == 0:
            return np.array([], dtype=customer_ids.dtype)
        weights = self._rng.pareto(PARETO_SHAPE, size=len(customer_ids)) + 1
        probabilities = weights / weights.sum()
        return self._rng.choice(customer_ids, size=count, p=probabilities)

    def generate_all(
        self,
        n_customers: int = DEFAULT_CUSTOMER_COUNT,
        n_products: int = DEFAULT_PRODUCT_COUNT,
        n_orders: int = DEFAULT_ORDER_COUNT,
    ) -> dict[str, pd.DataFrame]:
        """Generate and return all three related datasets as DataFrames."""
        customers = self.generate_customers(n_customers)
        products = self.generate_products(n_products)
        orders = self.generate_orders(n_orders, customers, products)
        return {"customers": customers, "products": products, "orders": orders}


def generate_dataset(
    output_dir: Path = RAW_DATA_DIR,
    customer_count: int = DEFAULT_CUSTOMER_COUNT,
    product_count: int = DEFAULT_PRODUCT_COUNT,
    order_count: int = DEFAULT_ORDER_COUNT,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Path]:
    """Generate CSV files in the schema consumed by the Spark analytics module."""
    if customer_count < 1:
        raise ValueError("customer_count must be at least 1")
    if product_count < 1:
        raise ValueError("product_count must be at least 1")
    if order_count < 0:
        raise ValueError("order_count cannot be negative")

    generator = SyntheticDataGenerator(seed=seed)
    customers = generator.generate_customers(customer_count)
    products = generator.generate_products(product_count)
    orders = generator.generate_orders(order_count, customers, products)

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "customers": output_dir / CUSTOMERS_FILENAME,
        "products": output_dir / PRODUCTS_FILENAME,
        "orders": output_dir / ORDERS_FILENAME,
    }

    customer_export = customers.assign(
        signup_date=customers["registration_date"].dt.strftime("%Y-%m-%d")
    )[["customer_id", "name", "email", "city", "signup_date"]]
    product_export = products.rename(
        columns={"name": "product_name", "price": "unit_price"}
    )[["product_id", "product_name", "category", "unit_price"]]
    order_export = orders.merge(
        products[["product_id", "price"]],
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    order_export["line_total"] = (
        order_export["quantity"] * order_export["price"]
    ).round(2)
    order_export["status"] = "delivered"
    order_export = order_export.rename(columns={"price": "unit_price"})[
        [
            "order_id",
            "customer_id",
            "product_id",
            "order_date",
            "quantity",
            "unit_price",
            "line_total",
            "status",
        ]
    ]

    customer_export.to_csv(files["customers"], index=False)
    product_export.to_csv(files["products"], index=False)
    order_export.to_csv(files["orders"], index=False)
    logger.info("Wrote generated CSV files to %s", output_dir)
    return files


def main() -> None:
    """Parse command-line options and generate CSV data for the Spark pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=DEFAULT_CUSTOMER_COUNT)
    parser.add_argument("--products", type=int, default=DEFAULT_PRODUCT_COUNT)
    parser.add_argument("--orders", type=int, default=DEFAULT_ORDER_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--output-dir", type=Path, default=RAW_DATA_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    generate_dataset(
        output_dir=args.output_dir,
        customer_count=args.customers,
        product_count=args.products,
        order_count=args.orders,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
