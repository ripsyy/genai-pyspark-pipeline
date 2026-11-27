"""Tests for synthetic e-commerce data generation."""

import csv
from decimal import Decimal
from pathlib import Path

import pytest

from src.data_generator import SyntheticDataGenerator, generate_dataset


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Load a generated CSV file as dictionaries for assertions."""
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_generate_dataset_creates_linked_csv_files(tmp_path: Path) -> None:
    """Generated orders should reference existing customers and products."""
    files = generate_dataset(
        output_dir=tmp_path,
        customer_count=3,
        product_count=2,
        order_count=8,
        seed=7,
    )

    customers = _read_csv(files["customers"])
    products = _read_csv(files["products"])
    orders = _read_csv(files["orders"])
    customer_ids = {row["customer_id"] for row in customers}
    product_ids = {row["product_id"] for row in products}

    assert len(customers) == 3
    assert len(products) == 2
    assert len(orders) == 8
    assert all(row["customer_id"] in customer_ids for row in orders)
    assert all(row["product_id"] in product_ids for row in orders)
    assert all(
        Decimal(row["line_total"])
        == int(row["quantity"]) * Decimal(row["unit_price"])
        for row in orders
    )


def test_generate_dataset_rejects_invalid_counts(tmp_path: Path) -> None:
    """Customer and product sets cannot be empty, and order count cannot be negative."""
    with pytest.raises(ValueError, match="customer_count"):
        generate_dataset(output_dir=tmp_path, customer_count=0)
    with pytest.raises(ValueError, match="product_count"):
        generate_dataset(output_dir=tmp_path, product_count=0)
    with pytest.raises(ValueError, match="order_count"):
        generate_dataset(output_dir=tmp_path, order_count=-1)


def test_synthetic_generator_returns_dataframes_with_pareto_skew() -> None:
    """DataFrames should have the requested fields and the expected 80/20 order split."""
    generator = SyntheticDataGenerator(seed=31)
    customers = generator.generate_customers(n_customers=10)
    products = generator.generate_products(n_products=5)
    orders = generator.generate_orders(n_orders=1_000)

    assert list(customers.columns) == [
        "customer_id",
        "name",
        "email",
        "age",
        "city",
        "country",
        "registration_date",
    ]
    assert list(products.columns) == [
        "product_id",
        "name",
        "category",
        "price",
        "stock",
        "rating",
    ]
    assert list(orders.columns) == [
        "order_id",
        "customer_id",
        "product_id",
        "quantity",
        "order_date",
    ]
    assert customers["age"].between(18, 100).all()
    assert products["category"].isin(
        {"Electronics", "Clothing", "Home", "Sports", "Books"}
    ).all()
    assert products["price"].between(10, 500).all()
    assert products["rating"].between(1, 5).all()
    assert orders["quantity"].between(1, 10).all()
    assert orders["customer_id"].isin(customers["customer_id"]).all()
    assert orders["product_id"].isin(products["product_id"]).all()
    assert orders["customer_id"].value_counts().nlargest(2).sum() >= 800
